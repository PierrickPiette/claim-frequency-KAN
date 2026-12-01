"""Kolmogorov-Arnold network (KAN) with one-hot inputs, built on ``pykan``, and its fits.

The KAN is ``kan.MultKAN`` (pykan 0.2.8, Liu et al., 2024) with B-spline edge
functions (SiLU base plus a cubic B-spline on a grid of ``G`` intervals), wrapped
as follows:

* inputs: the common feature set, continuous features first, then the integer
  codes of ``VehBrand`` and ``Region`` (last two columns), entered as one-hot
  indicators of every level; each indicator has its own univariate function, of
  which only the values at 0 and 1 matter;
* log link with exposure offset, ``mu = v * exp(b + g(z))``, where ``g`` is the
  KAN of width ``[n_in, ..., 1]`` and ``b`` a trainable intercept;
* at initialization the model is the homogeneous model: ``b`` is the log
  training frequency and the base and spline scales of the last KAN layer are
  zero, so that ``g = 0``;
* it is trained with the loop of the FNN (:func:`kanfreq.fnn.train_fnn`: Poisson
  loss, NAdam, mini-batches of 5,000 policies in a fixed order, early stopping on
  validation with the best weights kept), then the intercept is corrected in
  closed form for the balance property on train.

Choices specific to pykan: the symbolic branch and the storage of activations
are disabled during training (no pykan sparsification penalty); the spline grids
are placed on the observed range of the inputs of each layer
(``update_grid_from_samples``) on a fixed random training subsample, before
training and at the start of selected epochs, because the ranges of the hidden
nodes move during training. ``grid_eps = 1`` gives uniform grids (quantile grids
would have coincident knots for features with a large point mass, e.g.
``BonusMalus`` at 50).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from kan import MultKAN
from torch import nn

from kanfreq import fnn
from kanfreq.data import SPLITS, load_tensors
from kanfreq.metrics import metric_row, poisson_deviance
from kanfreq.utils import (
    config_fingerprint,
    configure_torch,
    output_dirs,
    run_parallel,
    set_seed,
    setup_logging,
    without,
)

log = logging.getLogger(__name__)


class OneHotKAN(nn.Module):
    """KAN whose last two input columns (``VehBrand``, ``Region`` codes) enter as one-hot indicators.

    Parameters
    ----------
    n_continuous : int
        Number of continuous (already scaled) input columns, placed first.
    n_levels : sequence of int
        Number of levels of ``VehBrand`` and ``Region``.
    hidden_layers : sequence of int
        Number of nodes of each hidden KAN layer (empty: the additive KAN).
    init_log_frequency : float
        Initial intercept: log of the homogeneous frequency.
    grid : int
        Number of grid intervals ``G`` of the B-splines.
    k : int
        Spline order.
    grid_eps : float
        Interpolation between quantile (0) and uniform (1) grids in grid updates.
    seed : int
        Seed passed to pykan (initialization of the KAN layers).
    """

    categorical_encoding = "onehot"

    def __init__(
        self,
        n_continuous: int,
        n_levels: Sequence[int],
        hidden_layers: Sequence[int],
        init_log_frequency: float,
        grid: int = 5,
        k: int = 3,
        grid_eps: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        self.n_levels = list(n_levels)
        self.width = [n_continuous + sum(n_levels), *hidden_layers, 1]
        self.kan = MultKAN(
            width=self.width,
            grid=grid,
            k=k,
            grid_eps=grid_eps,
            seed=seed,
            symbolic_enabled=False,
            save_act=False,
            auto_save=False,
        )
        self.intercept = nn.Parameter(torch.tensor(float(init_log_frequency)))
        last = self.kan.act_fun[-1]
        with torch.no_grad():
            last.scale_base.zero_()
            last.scale_sp.zero_()

    def kan_inputs(self, x: torch.Tensor) -> torch.Tensor:
        """Inputs of the KAN: continuous features and level indicators."""
        brand, region = x[:, -2].long(), x[:, -1].long()
        cats = (
            nn.functional.one_hot(brand, self.n_levels[0]).to(x.dtype),
            nn.functional.one_hot(region, self.n_levels[1]).to(x.dtype),
        )
        return torch.cat((x[:, :-2], *cats), dim=1)

    def log_frequency(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted log-frequency ``b + g(z)`` (one unit of exposure)."""
        return self.intercept + self.kan(self.kan_inputs(x)).flatten()

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Expected claim count ``v * exp(b + g(z))``."""
        return torch.exp(self.log_frequency(x)) * v

    @torch.no_grad()
    def update_grid(self, x: torch.Tensor) -> None:
        """Place the spline grids of every layer on the range of its inputs on ``x``.

        pykan refits the spline coefficients by least squares so that the
        learned functions are approximately preserved on ``x``. Every level must
        occur in ``x`` (otherwise the grid of its indicator would collapse to a
        point).
        """
        for col, n in zip((-2, -1), self.n_levels):
            missing = sorted(set(range(n)) - set(x[:, col].long().tolist()))
            if missing:
                raise ValueError(f"Levels {missing} of input column {col} absent from the grid sample.")
        self.kan.update_grid_from_samples(self.kan_inputs(x))
        # get_act (called by pykan) stores activations; release them.
        self.kan.save_act = False
        self.kan.acts = None
        self.kan.cache_data = None


def n_parameters(model: OneHotKAN) -> int:
    """Number of effective trainable parameters.

    Spline coefficients, base and spline scales of every edge and the intercept.
    Not counted: the spline grids, pykan's fixed affine
    parameters and masks, and the affine parameters of the symbolic branch,
    which is disabled (they never receive a gradient).
    """
    symbolic = {id(p) for p in model.kan.symbolic_fun.parameters()}
    return int(
        sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in symbolic)
    )


def n_edges(model: OneHotKAN) -> int:
    """Number of active edges (all edges before pruning)."""
    return int(sum(act.mask.sum() for act in model.kan.act_fun))


def grid_subsample(n: int, size: int, seed: int) -> torch.Tensor:
    """Fixed random subset of row indices used for the grid updates."""
    rng = np.random.default_rng(seed)
    return torch.as_tensor(np.sort(rng.choice(n, size=min(size, n), replace=False)))


def balance_adjustment(
    model: OneHotKAN, X: torch.Tensor, y: torch.Tensor, v: torch.Tensor
) -> float:
    """Balance property on the training set by correcting the intercept.

    With a log link, the Poisson score equation of the intercept is
    ``sum(y) = sum(mu)``; it is solved in closed form, all other parameters
    being fixed. Returns the correction added to the intercept.
    """
    mu = v.double() * torch.exp(predict_log_frequency(model, X))
    shift = float(torch.log(y.double().sum() / mu.sum()))
    with torch.no_grad():
        model.intercept += shift
    return shift


@torch.no_grad()
def predict_log_frequency(
    model: OneHotKAN, X: torch.Tensor, batch_size: int = 50_000
) -> torch.Tensor:
    """Predicted log-frequency, computed by chunks to bound memory use."""
    model.eval()
    return torch.cat(
        [model.log_frequency(X[i : i + batch_size]).double() for i in range(0, len(X), batch_size)]
    )


def predict_frequency(model: OneHotKAN, X: torch.Tensor, batch_size: int = 50_000) -> np.ndarray:
    """Predicted frequency ``exp(b + g(z))`` (one unit of exposure)."""
    return torch.exp(predict_log_frequency(model, X, batch_size)).numpy()


# --------------------------------------------------------------------------- fits (worker processes)

# Data of a worker process, loaded once by :func:`init_worker`.
_W: dict = {}


def init_worker(cfg: dict) -> None:
    """Initializer of the worker processes: threads, determinism, log file and data."""
    configure_torch(cfg["kan"]["torch_threads"])
    setup_logging(cfg, "03_kan_fit", console=False)
    _W.clear()
    _W.update(load_tensors(cfg), cfg=cfg)


def model_args(cfg: dict, tensors: dict, variant: str, seed: int) -> dict:
    """Constructor arguments of :class:`OneHotKAN` for a variant of ``kan.models`` and a seed."""
    k = cfg["kan"]
    return {
        "n_continuous": tensors["n_continuous"],
        "n_levels": tensors["n_levels"],
        "hidden_layers": list(k["models"][variant]["hidden_layers"]),
        "init_log_frequency": tensors["init_log_frequency"],
        "grid": k["grid"],
        "k": k["spline_order"],
        "grid_eps": k["grid_eps"],
        "seed": seed,
    }


def fit_job(variant: str, seed: int) -> dict:
    """Fit one KAN variant with one seed (in a worker process).

    Returns the constructor arguments, the state dict, the training history,
    the fitting time, the best epoch and the validation deviance (after the
    balance adjustment).
    """
    k = _W["cfg"]["kan"]
    X, y, v = _W["X"], _W["y"], _W["v"]
    set_seed(seed)
    args = model_args(_W["cfg"], _W, variant, seed)
    model = OneHotKAN(**args)
    grid_idx = grid_subsample(len(X["train"]), k["grid_sample_size"], seed)
    grid_epochs = set(k["grid_update_epochs"])

    def update_grid(epoch: int) -> None:
        if epoch in grid_epochs:
            model.update_grid(X["train"][grid_idx])

    optimizer = torch.optim.NAdam(model.parameters(), lr=k["lr"])
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    log.info("%s seed=%d: fit started", variant, seed)
    hist = fnn.train_fnn(
        model, X["train"], y["train"], v["train"], X["val"], y["val"], v["val"],
        optimizer, batch_size=k["batch_size"], n_epochs=k["n_epochs"],
        patience=k["patience"], shuffle=k["shuffle"], generator=gen,
        on_epoch_start=update_grid,
    )
    shift = balance_adjustment(model, X["train"], y["train"], v["train"]) if k["balance"] else 0.0
    fit_time = time.perf_counter() - t0
    best = min(hist, key=lambda h: h["val_loss"])
    freq_val = predict_frequency(model, X["val"])
    res = {
        "args": args,
        "state": model.state_dict(),
        "history": hist,
        "fit_time_s": fit_time,
        "best_epoch": best["epoch"],
        "n_epochs_run": len(hist),
        "balance_shift": shift,
        "n_params": n_parameters(model),
        "deviance_val": poisson_deviance(y["val"].numpy(), v["val"].numpy(), freq_val),
    }
    log.info("%s seed=%d: done in %.0fs, best epoch %d/%d, val deviance x100 = %.4f", variant, seed, fit_time,
             res["best_epoch"], res["n_epochs_run"], 100 * res["deviance_val"])
    return res


def fit_fingerprint(cfg: dict) -> dict:
    """Settings that determine the KAN fits (the data and every KAN setting but the number of workers)."""
    return {"data": without(cfg["data"]), "kan": without(cfg["kan"], "n_workers")}


def run_fits(cfg: dict) -> tuple[list[tuple[str, int]], list[dict]]:
    """Fit every KAN variant of ``kan.models`` with every seed in worker processes (cached).

    Returns the jobs ``(variant, seed)`` and their fit results.
    """
    k = cfg["kan"]
    jobs = [(variant, seed) for variant in k["models"] for seed in cfg["seeds"]]
    fits = run_parallel(fit_job, jobs, [fit_cache(cfg, *job) for job in jobs], k["n_workers"],
                        initializer=init_worker, initargs=(cfg,), fingerprint=fit_fingerprint(cfg))
    return jobs, fits


def fit_cache(cfg: dict, variant: str, seed: int):
    """Cache file of the fit of a variant and a seed (``models/<name>_s<seed>.pt``)."""
    return output_dirs(cfg)["models"] / f"{cfg['kan']['models'][variant]['name']}_s{seed}.pt"


def load_fit(cfg: dict, variant: str, seed: int) -> tuple[OneHotKAN, dict]:
    """Fitted KAN of a variant and a seed, and its fit results.

    Raises ``RuntimeError`` if the fit was made with other settings than those of ``cfg``.
    """
    path = fit_cache(cfg, variant, seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run notebooks/03_kan_fit.ipynb first.")
    res = torch.load(path, weights_only=False)
    if res.get("_fingerprint") != config_fingerprint(fit_fingerprint(cfg)):
        raise RuntimeError(f"{path.name} was fitted with other settings: run notebooks/03_kan_fit.ipynb again.")
    model = OneHotKAN(**res["args"])
    model.load_state_dict(res["state"])
    return model, res


def evaluate_fits(cfg: dict, tensors: dict, variant: str) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Metrics (train, validation, test) and validation / test predictions of every seed of a variant."""
    rows, preds = [], {"val": {}, "test": {}}
    name = cfg["kan"]["models"][variant]["name"]
    for seed in cfg["seeds"]:
        model, res = load_fit(cfg, variant, seed)
        for split in SPLITS:
            t0 = time.perf_counter()
            freq = predict_frequency(model, tensors["X"][split])
            rows.append(metric_row(name, variant, seed, split, tensors["claims"][split], tensors["exposure"][split],
                                   freq, n_params=res["n_params"], n_edges=n_edges(model), best_epoch=res["best_epoch"],
                                   fit_time_s=res["fit_time_s"], predict_time_s=time.perf_counter() - t0))
            if split in preds:
                preds[split][f"{variant}_s{seed}"] = freq
    return pd.DataFrame(rows), preds
