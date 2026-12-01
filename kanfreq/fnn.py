"""Feed-forward neural network (FNN) with one-hot inputs, and the CANN built on it, in PyTorch.

Follows the FNN example of the *AI Tools for Actuaries* material, with the one-hot
encoding of the paper:

* inputs: the common feature set, continuous features first, then the integer
  codes of ``VehBrand`` and ``Region`` (last two columns), entered as one-hot
  indicators of every level (computed on the fly from the codes);
* three hidden layers of 20, 15 and 10 ``tanh`` units;
* log link with exposure offset, ``mu = v * exp(f(x))``; the output layer is
  initialized at the homogeneous model (zero weights, bias = log training
  frequency);
* Poisson negative log-likelihood (summed and divided by the total exposure),
  NAdam, mini-batches of 5,000 policies in a fixed order (no shuffling); training
  stops when the validation loss has not improved for ``patience`` epochs and the
  weights of the best validation epoch are kept;
* balance-property adjustment: hidden layers frozen, output layer refitted on the
  whole training set in one batch.

CANN (combined actuarial neural network, Schelldorfer and Wuthrich, 2019): the
predictions of a Poisson GLM (``GLM2``, fitted on train and frozen) enter the FNN
as a fixed offset, ``mu = v * lambda_GLM(x) * exp(f(x))``, with the output layer of
``f`` initialized at zero, so that the untrained CANN is the GLM. Only the network
is trained, with the loop and the balance adjustment of the FNN.
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import init

from kanfreq.data import SPLITS, to_tensor
from kanfreq.metrics import metric_row
from kanfreq.utils import configure_torch, set_seed

log = logging.getLogger(__name__)

__all__ = ["FNN", "to_tensor", "n_parameters", "train_fnn", "balance_adjustment", "predict_frequency",
           "glm_offset", "cann_predict_frequency", "fit_seeds"]


class FNN(nn.Module):
    """FNN whose last two input columns (``VehBrand``, ``Region`` codes) enter as one-hot indicators.

    Parameters
    ----------
    n_continuous : int
        Number of continuous (already scaled) input columns, placed first.
    n_levels : sequence of int
        Number of levels of ``VehBrand`` and ``Region``.
    hidden_layers : sequence of int
        Number of units of each hidden layer (``tanh`` activation).
    init_log_frequency : float
        Initial output bias: log of the homogeneous frequency (0 for a CANN).
    """

    def __init__(
        self,
        n_continuous: int,
        n_levels: Sequence[int],
        hidden_layers: Sequence[int],
        init_log_frequency: float,
    ):
        super().__init__()
        self.n_levels = list(n_levels)
        sizes = [n_continuous + sum(n_levels), *hidden_layers]
        self.hidden_layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])
        )
        self.output_layer = nn.Linear(sizes[-1], 1)
        init.constant_(self.output_layer.weight, 0.0)
        init.constant_(self.output_layer.bias, init_log_frequency)

    def log_frequency(self, x: torch.Tensor) -> torch.Tensor:
        """Predicted log-frequency ``f(x)`` (one unit of exposure)."""
        brand, region = x[:, -2].long(), x[:, -1].long()
        cats = (
            nn.functional.one_hot(brand, self.n_levels[0]).to(x.dtype),
            nn.functional.one_hot(region, self.n_levels[1]).to(x.dtype),
        )
        z = torch.cat((x[:, :-2], *cats), dim=1)
        for layer in self.hidden_layers:
            z = torch.tanh(layer(z))
        return self.output_layer(z).flatten()

    def forward(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Expected claim count ``v * exp(f(x))``."""
        return torch.exp(self.log_frequency(x)) * v


def n_parameters(model: nn.Module) -> int:
    """Total number of parameters (weights and biases)."""
    return int(sum(p.numel() for p in model.parameters()))


def _epoch_loss(
    model: FNN,
    X: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor | None = None,
) -> float:
    """Poisson negative log-likelihood per unit of exposure (loss of the example).

    ``w`` is the exposure used for the normalization; by default the offset ``v``
    (they differ for a CANN, whose offset is the expected claim count of the GLM).
    """
    loss_fn = nn.PoissonNLLLoss(log_input=False, reduction="sum")
    model.eval()
    with torch.no_grad():
        return (loss_fn(model(X, v), y) / (v if w is None else w).sum()).item()


def train_fnn(
    model: FNN,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    v_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    v_val: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    n_epochs: int,
    patience: int | None = None,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
    keep_best: bool = True,
    on_epoch_start: Callable[[int], None] | None = None,
    w_train: torch.Tensor | None = None,
    w_val: torch.Tensor | None = None,
) -> list[dict]:
    """Mini-batch training loop of the example, with optional early stopping.

    The training loss of an epoch is the sum of the mini-batch losses divided
    by the total training exposure (as in the example, so it mixes weights from
    successive updates); the validation loss is computed after the epoch.
    ``w_train`` / ``w_val`` are the exposures used for these normalizations
    (default: the offsets ``v_train`` / ``v_val``); they only rescale the
    reported losses and do not change the fit.

    If ``keep_best``, the weights with the lowest validation loss are restored
    at the end. Training stops after ``patience`` epochs without improvement
    (``None``: never). ``on_epoch_start(epoch)``, if given, is called before
    each epoch (0-based), e.g. to update the spline grids of a KAN.

    Returns
    -------
    list of dict
        One entry per epoch: ``epoch``, ``loss``, ``val_loss``, ``time_s``.
    """
    loss_fn = nn.PoissonNLLLoss(log_input=False, reduction="sum")
    n = len(X_train)
    best_loss, best_state, best_epoch = float("inf"), None, -1
    history = []
    for epoch in range(n_epochs):
        t0 = time.perf_counter()
        if on_epoch_start is not None:
            on_epoch_start(epoch)
        model.train()
        order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            loss = loss_fn(model(X_train[idx], v_train[idx]), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= (v_train if w_train is None else w_train).sum().item()
        val_loss = _epoch_loss(model, X_val, y_val, v_val, w_val)
        history.append(
            {
                "epoch": epoch + 1,
                "loss": epoch_loss,
                "val_loss": val_loss,
                "time_s": time.perf_counter() - t0,
            }
        )
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            if keep_best:
                best_state = copy.deepcopy(model.state_dict())
        if (epoch + 1) % 10 == 0:
            log.info(
                "Epoch %d/%d, loss %.6f, val loss %.6f",
                epoch + 1, n_epochs, epoch_loss, val_loss,
            )
        if patience is not None and epoch - best_epoch >= patience:
            log.info("Early stopping at epoch %d (best %d)", epoch + 1, best_epoch + 1)
            break
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    return history


def balance_adjustment(
    model: FNN,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    v_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    v_val: torch.Tensor,
    lr: float,
    n_epochs: int,
    w_train: torch.Tensor | None = None,
    w_val: torch.Tensor | None = None,
) -> list[dict]:
    """Balance-property adjustment of the example.

    Hidden layers are frozen; the output layer is refitted with
    NAdam on the whole training set in one batch, and the last weights are kept
    (no checkpoint, as in the example). This brings the predicted number of
    training claims close to the observed one. ``w_train`` / ``w_val``: see
    :func:`train_fnn`.
    """
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.output_layer.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.NAdam(model.output_layer.parameters(), lr=lr)
    history = train_fnn(
        model, X_train, y_train, v_train, X_val, y_val, v_val, optimizer,
        batch_size=len(X_train), n_epochs=n_epochs, keep_best=False,
        w_train=w_train, w_val=w_val,
    )
    for p in model.parameters():
        p.requires_grad_(True)
    return history


def predict_frequency(model: FNN, X: torch.Tensor) -> np.ndarray:
    """Predicted frequency ``exp(f(x))`` (one unit of exposure)."""
    model.eval()
    with torch.no_grad():
        return torch.exp(model.log_frequency(X)).double().numpy()

# --------------------------------------------------------------------------- CANN


def glm_offset(exposure: np.ndarray, glm_frequency: np.ndarray) -> torch.Tensor:
    """Offset of the CANN network: expected claim count of the GLM, ``v * lambda_GLM(x)``."""
    return to_tensor(np.asarray(exposure, dtype=float) * np.asarray(glm_frequency, dtype=float))


def cann_predict_frequency(model: FNN, X: torch.Tensor, glm_frequency: np.ndarray) -> np.ndarray:
    """Predicted frequency of a CANN, ``lambda_GLM(x) * exp(f(x))`` (one unit of exposure)."""
    return np.asarray(glm_frequency, dtype=float) * predict_frequency(model, X)


# --------------------------------------------------------------------------- fits


def fit_seeds(
    cfg: dict,
    tensors: dict,
    variant: str,
    baseline: dict[str, np.ndarray] | None = None,
    extra_params: int = 0,
    extra_fit_time: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Fit the FNN (or, with ``baseline``, the CANN) with every seed and evaluate it.

    ``tensors`` is the output of :func:`kanfreq.data.load_tensors`. ``baseline``
    holds the GLM frequency of every split (CANN); ``extra_params`` and
    ``extra_fit_time`` (GLM coefficients and fitting time) are added to the
    reported complexity and fitting time. Returns the metrics (one row per seed
    and split), the predicted frequencies of the validation and test sets (one
    column ``<variant>_s<seed>`` per seed) and the training histories.
    """
    f = cfg["fnn"]
    configure_torch(f.get("torch_threads"))
    X, y, claims, exposure = tensors["X"], tensors["y"], tensors["claims"], tensors["exposure"]
    w = {s: to_tensor(exposure[s]) for s in SPLITS}
    if baseline is None:
        model_name, v = "mlp_onehot", w
        init_log_freq = float(np.log(claims["train"].sum() / exposure["train"].sum()))
        predict: Callable = lambda m, s: predict_frequency(m, X[s])  # noqa: E731
    else:
        model_name = "cann_onehot"
        v = {s: glm_offset(exposure[s], baseline[s]) for s in SPLITS}
        init_log_freq = 0.0
        predict = lambda m, s: cann_predict_frequency(m, X[s], baseline[s])  # noqa: E731

    rows, preds, histories = [], {"val": {}, "test": {}}, []
    for seed in cfg["seeds"]:
        set_seed(seed)
        model = FNN(tensors["n_continuous"], tensors["n_levels"], f["hidden_layers"], init_log_freq)
        optimizer = torch.optim.NAdam(model.parameters())
        gen = torch.Generator().manual_seed(seed)
        t0 = time.perf_counter()
        hist = train_fnn(
            model, X["train"], y["train"], v["train"], X["val"], y["val"], v["val"],
            optimizer, batch_size=f["batch_size"], n_epochs=f["n_epochs"],
            patience=f["patience"], shuffle=f["shuffle"], generator=gen,
            w_train=w["train"], w_val=w["val"],
        )
        histories += [{"seed": seed, "stage": "fit", **h} for h in hist]
        best = min(hist, key=lambda h: h["val_loss"])
        log.info("%s seed=%d: best epoch %d, val loss %.6f", variant, seed, best["epoch"], best["val_loss"])
        hist = balance_adjustment(
            model, X["train"], y["train"], v["train"], X["val"], y["val"], v["val"],
            lr=f["balance"]["lr"], n_epochs=f["balance"]["n_epochs"], w_train=w["train"], w_val=w["val"],
        )
        histories += [{"seed": seed, "stage": "balance", **h} for h in hist]
        fit_time = time.perf_counter() - t0 + extra_fit_time
        complexity = {"n_params": n_parameters(model) + extra_params, "best_epoch": best["epoch"]}
        if baseline is not None:
            complexity["n_params_network"] = n_parameters(model)
        for split in SPLITS:
            t1 = time.perf_counter()
            freq = predict(model, split)
            rows.append(metric_row(model_name, variant, seed, split, claims[split], exposure[split], freq,
                                   **complexity, fit_time_s=fit_time, predict_time_s=time.perf_counter() - t1))
            if split in preds:
                preds[split][f"{variant}_s{seed}"] = freq
        log.info("%s seed=%d: test deviance x100 = %.4f", variant, seed, 100 * rows[-1]["poisson_deviance"])
    return pd.DataFrame(rows), preds, pd.DataFrame(histories)
