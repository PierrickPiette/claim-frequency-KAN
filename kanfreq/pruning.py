"""Pruning of a fitted KAN (:class:`kanfreq.kan.OneHotKAN`): edge removal, criteria, paths and selection.

The unit of pruning is the edge (one univariate activation function); an input
(continuous feature or level indicator) or a hidden node disappears when all its
edges are removed. Two criteria choose the edges to remove:

* **attribution scores** of pykan (Liu et al., 2024b, *KAN 2.0*, Section 4.1):
  node and edge scores propagated backwards from the output, built from the
  standard deviations of the activations on a sample.
  :func:`prune_attribution` follows the semantics of pykan's ``prune``, in one
  shot: hidden nodes (and, as in ``prune_input``, inputs) with a node score below
  ``node_th`` are removed, the scores are recomputed, then the edges with a
  score below ``edge_th`` are removed. :func:`prune_top_attribution` keeps the
  ``n_keep`` edges with the highest scores instead (path indexed by the number
  of edges, used for the additive KAN);
* **deviance scores** (not from the KAN literature; the analogue of a GLM
  ``drop1``): :func:`removal_deviances` gives, for every active edge, the
  training Poisson deviance of the model with that edge removed and the
  intercept re-balanced, computed exactly and without refitting.

Removal uses pykan's edge masks, so a pruned model keeps the class and the
constructor arguments of the unpruned one (its state dict holds the masks). The
removed function is replaced by a constant, absorbed in the bias of the node it
feeds (:func:`remove_edges`):

* edge from a one-hot indicator: its value at 0, so that a level whose edges
  are all removed is pooled with the *reference class* of its variable (the
  levels whose indicators are all removed);
* any other edge: its mean on a fixed sample (training subsample).

Limitations: sum nodes only (no multiplication nodes); the
deviance scores are implemented for the additive KAN (no hidden layer) and for
one hidden layer; the attribution scores
inherit pykan's dependence on the spread of the activations (for an indicator
of prevalence ``p``, the edge score scales with ``sqrt(p (1 - p))``, so rare
levels get low scores whatever their effect).
"""

from __future__ import annotations

import copy
import logging
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from kan.spline import coef2curve

from kanfreq import fnn
from kanfreq import kan as kan_mod
from kanfreq.data import SPLITS, load_tensors
from kanfreq.metrics import bootstrap_se_of_differences, metric_row, poisson_deviance, poisson_deviance_by_policy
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

Edge = tuple[int, int]  # (input node i, output node j) of a layer


def _check_sum_nodes(model: kan_mod.OneHotKAN) -> None:
    if any(w[1] for w in model.kan.width):
        raise NotImplementedError("Pruning is implemented for sum nodes only.")


def depth(model: kan_mod.OneHotKAN) -> int:
    """Number of KAN layers."""
    return len(model.kan.act_fun)


def edge_mask(model: kan_mod.OneHotKAN, layer: int) -> torch.Tensor:
    """Mask of the edges of ``layer``, shape ``(in, out)`` (pykan layout, 1 = active)."""
    return model.kan.act_fun[layer].mask


def active_edges(model: kan_mod.OneHotKAN, layer: int) -> list[Edge]:
    """Active edges ``(i, j)`` of ``layer``."""
    return [tuple(e) for e in torch.nonzero(edge_mask(model, layer) > 0).tolist()]


def indicator_inputs(model: kan_mod.OneHotKAN) -> set[int]:
    """Indices of the KAN inputs that are one-hot level indicators."""
    if model.categorical_encoding != "onehot":
        return set()
    n_in = model.kan.width_in[0]
    return set(range(n_in - sum(model.n_levels), n_in))


def _node_affine(model: kan_mod.OneHotKAN, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(a, b)`` such that the nodes fed by ``layer`` take the value ``a * sum + b``."""
    kan = model.kan
    a = kan.node_scale[layer] * kan.subnode_scale[layer]
    b = kan.node_scale[layer] * kan.subnode_bias[layer] + kan.node_bias[layer]
    return a, b


@torch.no_grad()
def layer_inputs(model: kan_mod.OneHotKAN, x: torch.Tensor) -> list[torch.Tensor]:
    """Inputs of every KAN layer on ``x`` (raw features), then the KAN output.

    Reproduces the forward pass of pykan for sum nodes, so that
    ``model.log_frequency(x) == model.intercept + layer_inputs(model, x)[-1][:, 0]``.
    """
    _check_sum_nodes(model)
    z = model.kan_inputs(x)
    acts = [z]
    for layer in range(depth(model)):
        y = model.kan.act_fun[layer](z)[0]
        a, b = _node_affine(model, layer)
        z = a * y + b
        acts.append(z)
    return acts


@torch.no_grad()
def edge_outputs(model: kan_mod.OneHotKAN, layer: int, x_layer: torch.Tensor) -> torch.Tensor:
    """Values of every (masked) activation of ``layer``, shape ``(N, out, in)``."""
    return model.kan.act_fun[layer](x_layer)[2]


def edge_function(model: kan_mod.OneHotKAN, layer: int, i: int, j: int, x: torch.Tensor) -> torch.Tensor:
    """Value of the (masked) activation ``phi_{layer, j, i}`` at the points ``x`` (1-D)."""
    act = model.kan.act_fun[layer]
    spline = coef2curve(x[:, None], act.grid[i : i + 1], act.coef[i : i + 1, j : j + 1], act.k)[:, 0, 0]
    return act.mask[i, j] * (act.scale_base[i, j] * act.base_fun(x) + act.scale_sp[i, j] * spline)


@torch.no_grad()
def removal_constants(
    model: kan_mod.OneHotKAN, layer: int, edges: Iterable[Edge], x_sample: torch.Tensor
) -> dict[Edge, float]:
    """Constant replacing each edge when it is removed (see the module docstring)."""
    edges = list(edges)
    if not edges:
        return {}
    x_layer = layer_inputs(model, x_sample)[layer]
    mean = edge_outputs(model, layer, x_layer).mean(dim=0)
    at_zero = edge_outputs(model, layer, torch.zeros(1, x_layer.shape[1]))[0]
    indicators = indicator_inputs(model) if layer == 0 else set()
    return {(i, j): float(at_zero[j, i] if i in indicators else mean[j, i]) for i, j in edges}


@torch.no_grad()
def remove_edges(
    model: kan_mod.OneHotKAN, layer: int, edges: Iterable[Edge], x_sample: torch.Tensor
) -> None:
    """Remove ``edges`` of ``layer``, absorbing their constants in the node biases.

    All constants are computed on the model before any of the removals.
    """
    kan = model.kan
    for (i, j), c in removal_constants(model, layer, edges, x_sample).items():
        kan.subnode_bias[layer].data[j] += kan.subnode_scale[layer].data[j] * c
        kan.act_fun[layer].mask.data[i, j] = 0.0


@torch.no_grad()
def remove_dead_nodes(model: kan_mod.OneHotKAN, x_sample: torch.Tensor) -> None:
    """Remove the edges of hidden nodes left without inputs or without outputs.

    A hidden node without active incoming edge is a constant, so its outgoing
    edges are replaced by their (exact) constant values; the incoming edges of a
    node without active outgoing edge have no effect and are masked.
    """
    changed = True
    while changed:
        changed = False
        for layer in range(1, depth(model)):
            m_in, m_out = edge_mask(model, layer - 1), edge_mask(model, layer)
            for j in range(m_out.shape[0]):
                has_in, has_out = bool(m_in[:, j].any()), bool(m_out[j].any())
                if has_out and not has_in:
                    out = torch.nonzero(m_out[j]).flatten().tolist()
                    remove_edges(model, layer, [(j, o) for o in out], x_sample)
                    changed = True
                elif has_in and not has_out:
                    m_in.data[:, j] = 0.0
                    changed = True


def structure(model: kan_mod.OneHotKAN) -> dict:
    """Active edges, inputs and hidden nodes, and effective number of parameters.

    ``n_params`` counts, for every active edge, its spline coefficients and its
    base and spline scales, plus the intercept; for the unpruned model it
    equals :func:`kanfreq.kan.n_parameters`.
    """
    masks = [edge_mask(model, layer) for layer in range(depth(model))]
    n_edges = [int(m.sum()) for m in masks]
    per_edge = [act.coef.shape[-1] + 2 for act in model.kan.act_fun]
    hidden = [int((m.sum(dim=1) > 0).sum()) for m in masks[1:]]
    return {
        "n_edges": sum(n_edges),
        "n_edges_by_layer": n_edges,
        "active_inputs": torch.nonzero(masks[0].sum(dim=1) > 0).flatten().tolist(),
        "n_hidden": hidden,
        "n_params": sum(n * p for n, p in zip(n_edges, per_edge)) + 1,
    }


@torch.no_grad()
def attribution_scores(
    model: kan_mod.OneHotKAN, x: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """pykan attribution scores on ``x`` (raw features).

    Returns the edge scores of every layer, shape ``(out, in)``, and the node
    scores of every layer of nodes (inputs first, output last, equal to 1).
    """
    kan = model.kan
    model.eval()
    kan.save_act = True
    try:
        kan(model.kan_inputs(x))
        kan.attribute(plot=False)
        edges = [s.detach().clone() for s in kan.edge_scores]
        nodes = [s.detach().clone() for s in kan.node_scores]
    finally:
        # Release the stored activations (as in OneHotKAN.update_grid).
        kan.save_act = False
        kan.acts = kan.cache_data = None
        kan.spline_preacts, kan.spline_postacts, kan.spline_postsplines = [], [], []
        kan.acts_premult = []
    return edges, nodes


@torch.no_grad()
def prune_attribution(
    model: kan_mod.OneHotKAN, x_sample: torch.Tensor, edge_th: float, node_th: float
) -> None:
    """One-shot pruning by attribution scores (semantics of pykan's ``prune``), in place.

    1. Inputs and hidden nodes with a node score below ``node_th`` lose all their
       edges (pykan's ``prune_input`` and ``prune_node``).
    2. The scores are recomputed; active edges with a score below ``edge_th``
       are removed (pykan's ``prune_edge``).
    """
    _, nodes = attribution_scores(model, x_sample)
    for layer in range(depth(model)):
        dead = set(torch.nonzero(nodes[layer] < node_th).flatten().tolist())
        remove_edges(model, layer, [e for e in active_edges(model, layer) if e[0] in dead], x_sample)
    remove_dead_nodes(model, x_sample)
    edges, _ = attribution_scores(model, x_sample)
    for layer in range(depth(model)):
        low = [(i, j) for i, j in active_edges(model, layer) if edges[layer][j, i] < edge_th]
        remove_edges(model, layer, low, x_sample)
    remove_dead_nodes(model, x_sample)


@torch.no_grad()
def prune_top_attribution(model: kan_mod.OneHotKAN, x_sample: torch.Tensor, n_keep: int) -> None:
    """One-shot pruning that keeps the ``n_keep`` edges with the highest attribution scores, in place.

    Intended for the additive KAN: without hidden node, every edge score is the
    spread of the edge's activation divided by a spread common to all the edges,
    so the thresholds of :func:`prune_attribution` keep top-ranked edges and this
    path, indexed by the number of edges, contains every point of the threshold
    path. Ties are broken by the order of the edges.
    """
    edges, _ = attribution_scores(model, x_sample)
    ranked = sorted(
        ((float(edges[layer][j, i]), layer, i, j)
         for layer in range(depth(model)) for i, j in active_edges(model, layer)),
        key=lambda c: -c[0],
    )
    drop = ranked[n_keep:]
    for layer in range(depth(model)):
        remove_edges(model, layer, [(i, j) for _, lay, i, j in drop if lay == layer], x_sample)
    remove_dead_nodes(model, x_sample)


@torch.no_grad()
def removal_deviances(
    model: kan_mod.OneHotKAN,
    X: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    x_sample: torch.Tensor,
    chunk_size: int = 50_000,
) -> tuple[float, pd.DataFrame]:
    """Training deviance after the removal of each active edge (additive KAN or one hidden layer).

    For every active edge, the edge is replaced by its removal constant
    (:func:`removal_constants`, on ``x_sample``), the intercept is re-fitted in
    closed form (balance property) and the exposure-weighted mean Poisson
    deviance on ``(X, y, v)`` is computed; no other parameter is refitted. The
    computation is exact and done by chunks: in the additive KAN a removed edge
    changes one term of the predictor; with one hidden layer a removed
    first-layer edge only changes one hidden node, hence one second-layer
    activation.

    Returns
    -------
    base : float
        Deviance of the current model with its intercept re-fitted.
    scores : DataFrame
        One row per active edge: ``layer``, ``i``, ``j``, ``deviance``,
        ``delta`` (deviance minus ``base``).
    """
    _check_sum_nodes(model)
    if depth(model) not in (1, 2):
        raise NotImplementedError("Deviance scores are implemented for the additive KAN and one hidden layer.")
    model.eval()
    sums = _removal_sums_additive if depth(model) == 1 else _removal_sums_hidden
    edges, s_mu, s_yeta = sums(model, X, y, v, x_sample, chunk_size)

    yd, vd = y.double(), v.double()
    sum_y, sum_v = yd.sum(), vd.sum()
    const = torch.special.xlogy(yd, yd).sum() - (yd * torch.log(vd)).sum()
    shift = torch.log(sum_y / s_mu)
    dev = (2.0 / sum_v * (const - s_yeta - shift * sum_y)).numpy()
    scores = pd.DataFrame(edges, columns=["layer", "i", "j"])
    scores["deviance"] = dev[1:]
    scores["delta"] = scores["deviance"] - dev[0]
    return float(dev[0]), scores


def _removal_sums_additive(
    model: kan_mod.OneHotKAN, X: torch.Tensor, y: torch.Tensor, v: torch.Tensor, x_sample: torch.Tensor,
    chunk_size: int,
) -> tuple[list[tuple[int, int, int]], torch.Tensor, torch.Tensor]:
    """Candidate edges and the sums ``sum v exp(eta)``, ``sum y eta`` (current model first), no hidden layer."""
    e0 = active_edges(model, 0)
    c0 = removal_constants(model, 0, e0, x_sample)
    a0, b0 = _node_affine(model, 0)
    consts = torch.tensor([c0[e] for e in e0], dtype=torch.float32)
    idx = torch.tensor([i for i, _ in e0], dtype=torch.long)
    s_mu = torch.zeros(1 + len(e0), dtype=torch.float64)
    s_yeta = torch.zeros(1 + len(e0), dtype=torch.float64)
    for start in range(0, len(X), chunk_size):
        xc, yc, vc = (t[start : start + chunk_size] for t in (X, y, v))
        post0 = edge_outputs(model, 0, model.kan_inputs(xc))[:, 0, :]  # (N, in)
        eta = model.intercept + a0[0] * post0.sum(dim=1) + b0[0]
        etas = torch.cat([eta[:, None], eta[:, None] + a0[0] * (consts - post0[:, idx])], dim=1).double()
        s_mu += (vc.double()[:, None] * torch.exp(etas)).sum(dim=0)
        s_yeta += (yc.double()[:, None] * etas).sum(dim=0)
    return [(0, i, j) for i, j in e0], s_mu, s_yeta


def _removal_sums_hidden(
    model: kan_mod.OneHotKAN, X: torch.Tensor, y: torch.Tensor, v: torch.Tensor, x_sample: torch.Tensor,
    chunk_size: int,
) -> tuple[list[tuple[int, int, int]], torch.Tensor, torch.Tensor]:
    """Candidate edges and the sums ``sum v exp(eta)``, ``sum y eta`` (current model first), one hidden layer."""
    # First-layer candidates grouped by the hidden node they feed.
    by_node = {j: [i for i, jj in active_edges(model, 0) if jj == j] for j in range(model.kan.width_in[1])}
    e0 = [(i, j) for j, inputs in by_node.items() for i in inputs]
    e1 = active_edges(model, 1)
    c0 = removal_constants(model, 0, e0, x_sample)
    c1 = removal_constants(model, 1, e1, x_sample)
    a0, b0 = _node_affine(model, 0)
    a1, b1 = _node_affine(model, 1)
    consts1 = torch.tensor([c1[e] for e in e1], dtype=torch.float32)
    idx1 = torch.tensor([j for j, _ in e1], dtype=torch.long)
    n_cand = 1 + len(e0) + len(e1)
    s_mu = torch.zeros(n_cand, dtype=torch.float64)
    s_yeta = torch.zeros(n_cand, dtype=torch.float64)

    for start in range(0, len(X), chunk_size):
        xc, yc, vc = (t[start : start + chunk_size] for t in (X, y, v))
        post0 = edge_outputs(model, 0, model.kan_inputs(xc))  # (N, hidden, in)
        hid = a0 * post0.sum(dim=2) + b0
        post1 = edge_outputs(model, 1, hid)[:, 0, :]  # (N, hidden)
        eta = model.intercept + a1[0] * post1.sum(dim=1) + b1[0]
        cols = [eta[:, None]]
        for j, inputs in by_node.items():
            if not inputs:
                continue
            consts = torch.tensor([c0[(i, j)] for i in inputs], dtype=hid.dtype)
            h_new = hid[:, j : j + 1] + a0[j] * (consts - post0[:, j, inputs])  # (N, n_j)
            phi = edge_function(model, 1, j, 0, h_new.reshape(-1)).reshape(h_new.shape)
            cols.append(eta[:, None] + a1[0] * (phi - post1[:, j : j + 1]))
        cols.append(eta[:, None] + a1[0] * (consts1 - post1[:, idx1]))
        etas = torch.cat(cols, dim=1).double()
        s_mu += (vc.double()[:, None] * torch.exp(etas)).sum(dim=0)
        s_yeta += (yc.double()[:, None] * etas).sum(dim=0)
    return [(0, i, j) for i, j in e0] + [(1, j, o) for j, o in e1], s_mu, s_yeta


def finetune(
    model: kan_mod.OneHotKAN,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    v_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    v_val: torch.Tensor,
    lr: float,
    n_epochs: int,
    patience: int,
    batch_size: int,
    balance: bool = True,
) -> dict:
    """Fine-tune a pruned KAN, in place (masked edges stay removed).

    The intercept is first re-balanced on train; the model is then trained with
    the loop of the unpruned KAN (NAdam, Poisson loss, early stopping on
    validation, best weights kept), without grid update, and re-balanced. If the
    validation deviance does not improve, the model before fine-tuning is kept.

    Returns
    -------
    dict
        ``deviance_val_pruned`` (before fine-tuning, re-balanced),
        ``deviance_val`` (retained), ``history``, ``kept_finetuned``.
    """
    if balance:
        kan_mod.balance_adjustment(model, X_train, y_train, v_train)
    dev0 = poisson_deviance(y_val.numpy(), v_val.numpy(), kan_mod.predict_frequency(model, X_val))
    state0 = copy.deepcopy(model.state_dict())
    optimizer = torch.optim.NAdam(model.parameters(), lr=lr)
    hist = fnn.train_fnn(
        model, X_train, y_train, v_train, X_val, y_val, v_val, optimizer,
        batch_size=batch_size, n_epochs=n_epochs, patience=patience, shuffle=False,
    )
    if balance:
        kan_mod.balance_adjustment(model, X_train, y_train, v_train)
    dev1 = poisson_deviance(y_val.numpy(), v_val.numpy(), kan_mod.predict_frequency(model, X_val))
    keep = dev1 < dev0
    if not keep:
        model.load_state_dict(state0)
    return {
        "deviance_val_pruned": dev0,
        "deviance_val": dev1 if keep else dev0,
        "history": hist,
        "kept_finetuned": bool(keep),
    }


def describe_inputs(model: kan_mod.OneHotKAN, names: list[str]) -> pd.DataFrame:
    """Number of active edges of every KAN input, with its name (e.g. ``Region=R24``)."""
    m = edge_mask(model, 0)
    return pd.DataFrame({"input": names, "n_edges": m.sum(dim=1).int().numpy()})


def input_names(model: kan_mod.OneHotKAN, features: list[str], mappings: dict[str, list]) -> list[str]:
    """Names of the KAN inputs: continuous features, then ``variable=level`` indicators."""
    cat_cols = features[-2:]
    names = list(features[:-2])
    for col in cat_cols:
        names += [f"{col}={lev}" for lev in mappings[col]]
    return names


def level_groups(model: kan_mod.OneHotKAN, features: list[str], mappings: dict[str, list]) -> dict[str, dict]:
    """Levels with at least one active edge, and levels pooled in the reference class."""
    names = input_names(model, features, mappings)
    active = set(structure(model)["active_inputs"])
    out = {}
    for col in features[-2:]:
        idx = [k for k, n in enumerate(names) if n.startswith(f"{col}=")]
        kept = [names[k].split("=", 1)[1] for k in idx if k in active]
        pooled = [names[k].split("=", 1)[1] for k in idx if k not in active]
        out[col] = {"kept": kept, "pooled": pooled}
    return out


# --------------------------------------------------------------------------- pruning paths (worker processes)
#
# Protocol of the paper. Each fitted KAN (one per seed) is pruned edge by edge with two criteria:
#
# * ``attr``: attribution scores, one-shot pruning at each point of the path (a threshold for
#   ``KAN-onehot``, a number of retained edges for ``KAN-additive``), then fine-tuning;
# * ``dev``: greedy backward elimination; at each step the training deviance after the removal of each
#   active edge is computed (intercept re-balanced, no refit) and the ``batch_fraction`` share of the active
#   edges (at least one) with the lowest increase is removed, without going below the next checkpoint; the
#   model is fine-tuned, and a point of the path recorded, when the number of active edges first falls to or
#   below each checkpoint.
#
# The retained model of each criterion is the most parsimonious point of the path whose mean validation
# deviance over the seeds is at most the mean of the unpruned model plus a tolerance: its s.d. over the seeds
# (``one_sd``, ``KAN-onehot``) or the bootstrap s.e. of the difference with the unpruned model
# (``one_se_bootstrap``, ``KAN-additive``). The test set is evaluated for the retained models only.

METHODS = ("attr", "dev")

# Data of a worker process, loaded once by :func:`init_worker`.
_W: dict = {}


def source_name(cfg: dict, source: str) -> str:
    """Prefix of the output files of the pruning of ``source`` (e.g. ``kan_onehot_pruned``)."""
    return cfg["pruning"][source]["name"]


def attr_by_edges(attr_cfg: dict) -> bool:
    """Whether the ``attr`` path is indexed by the number of retained edges (else by thresholds)."""
    return attr_cfg.get("path", "threshold") == "n_edges"


def path_param(attr_cfg: dict, method: str) -> str:
    """Column that indexes the points of the path of ``method``."""
    if method == "dev":
        return "checkpoint"
    return "n_keep" if attr_by_edges(attr_cfg) else "edge_th"


def attr_points(attr_cfg: dict, n_edges: int | None = None) -> list:
    """Points of the ``attr`` path: thresholds (ascending) or numbers of retained edges (descending)."""
    if not attr_by_edges(attr_cfg):
        return sorted(attr_cfg["edge_thresholds"])
    if attr_cfg["n_keep"] == "all":
        return list(range(n_edges, -1, -1))
    return sorted(attr_cfg["n_keep"], reverse=True)


def load_pruning_data(cfg: dict) -> dict:
    """Tensors of :func:`kanfreq.data.load_tensors` and the fixed training subsample ``X_sample``."""
    out = load_tensors(cfg)
    p = cfg["pruning"]
    rng = np.random.default_rng(p["sample_seed"])
    n = len(out["X"]["train"])
    idx = np.sort(rng.choice(n, size=min(p["sample_size"], n), replace=False))
    out["X_sample"] = out["X"]["train"][idx]
    return out


def init_worker(cfg: dict, source: str) -> None:
    """Initializer of the worker processes: threads, determinism, log file and data."""
    configure_torch(cfg["pruning"]["torch_threads"])
    setup_logging(cfg, f"{source_name(cfg, source)}_paths", console=False)
    _W.clear()
    _W.update(load_pruning_data(cfg), cfg=cfg, source=source)


def _point(model: kan_mod.OneHotKAN, ft: dict) -> dict:
    """Structure and deviances of a fine-tuned point of a path."""
    st = structure(model)
    freq = kan_mod.predict_frequency(model, _W["X"]["train"])
    groups = level_groups(model, _W["features"], _W["mappings"])
    n_cont = model.kan.width_in[0] - sum(model.n_levels)
    by_layer = st["n_edges_by_layer"]
    return {
        "n_edges": st["n_edges"],
        "n_edges_l0": by_layer[0],
        "n_edges_l1": by_layer[1] if len(by_layer) > 1 else 0,  # 0 for the additive KAN
        "n_hidden": st["n_hidden"][0] if st["n_hidden"] else 0,
        "n_continuous": sum(i < n_cont for i in st["active_inputs"]),
        **{f"n_levels_{col}": len(g["kept"]) for col, g in groups.items()},
        "n_params": st["n_params"],
        "deviance_train": poisson_deviance(_W["y"]["train"].numpy(), _W["v"]["train"].numpy(), freq),
        "deviance_val_pruned": ft["deviance_val_pruned"],
        "deviance_val": ft["deviance_val"],
        "kept_finetuned": ft["kept_finetuned"],
        "finetune_epochs": len(ft["history"]),
    }


def _finetune(model: kan_mod.OneHotKAN) -> dict:
    f = _W["cfg"]["pruning"]["finetune"]
    X, y, v = _W["X"], _W["y"], _W["v"]
    return finetune(
        model, X["train"], y["train"], v["train"], X["val"], y["val"], v["val"],
        lr=f["lr"], n_epochs=f["n_epochs"], patience=f["patience"],
        batch_size=f["batch_size"], balance=f["balance"],
    )


def job_attr(seed: int, point: float | int) -> dict:
    """Attribution pruning of the fitted KAN of ``seed`` at one point of the path, then fine-tuning."""
    cfg, source = _W["cfg"], _W["source"]
    a = cfg["pruning"][source]["attr"]
    set_seed(seed)
    model, _ = kan_mod.load_fit(cfg, source, seed)
    k = attr_points(a, structure(model)["n_edges"]).index(point)
    t0 = time.perf_counter()
    if attr_by_edges(a):
        prune_top_attribution(model, _W["X_sample"], n_keep=int(point))
    else:
        prune_attribution(model, _W["X_sample"], edge_th=point, node_th=point * a["node_ratio"])
    ft = _finetune(model)
    elapsed = time.perf_counter() - t0
    row = {"method": "attr", "seed": seed, "step": k, path_param(a, "attr"): point, **_point(model, ft),
           "time_s": elapsed}
    log.info("attr seed=%d point=%g: %d edges, val deviance x100 = %.4f (%.0fs)", seed, point, row["n_edges"],
             100 * row["deviance_val"], elapsed)
    hist = [{"method": "attr", "seed": seed, "step": k, **h} for h in ft["history"]]
    return {"rows": [row], "states": {point: copy.deepcopy(model.state_dict())}, "history": hist, "order": []}


def job_dev(seed: int) -> dict:
    """Greedy deviance-based elimination of the edges of the fitted KAN of ``seed``, with fine-tuning."""
    cfg, source = _W["cfg"], _W["source"]
    p = cfg["pruning"][source]["dev"]
    X, y, v = _W["X"], _W["y"], _W["v"]
    set_seed(seed)
    model, _ = kan_mod.load_fit(cfg, source, seed)
    names = input_names(model, _W["features"], _W["mappings"])
    # First-layer edges feed the output directly in the additive KAN.
    target = (lambda j: "output") if depth(model) == 1 else (lambda j: f"h{j}")
    n_edges, step = structure(model)["n_edges"], 0
    # "all": a point after every removal (with batch_fraction 0, one edge per step).
    pending = list(range(n_edges, -1, -1)) if p["checkpoints"] == "all" else sorted(p["checkpoints"], reverse=True)
    rows, states, hist, order = [], {}, [], []
    t0 = time.perf_counter()
    while True:
        reached = [t for t in pending if t >= n_edges]
        if reached:
            # One fine-tuned point, shared by every checkpoint skipped by the last removal.
            ft = _finetune(model)
            point = _point(model, ft)
            for t in reached:
                rows.append({"method": "dev", "seed": seed, "step": step, "checkpoint": t, **point,
                             "time_s": time.perf_counter() - t0})
                # A copy: state_dict() shares the tensors that the next removals modify in place.
                states[t] = copy.deepcopy(model.state_dict())
            hist += [{"method": "dev", "seed": seed, "step": step, "checkpoint": reached[-1], **h}
                     for h in ft["history"]]
            log.info("dev seed=%d: checkpoint %d reached (%d edges) after %.0fs, val deviance x100 = %.4f",
                     seed, reached[-1], n_edges, time.perf_counter() - t0, 100 * point["deviance_val"])
            pending = [t for t in pending if t < n_edges]
        if n_edges == 0 or not pending:
            break
        base, scores = removal_deviances(model, X["train"], y["train"], v["train"], _W["X_sample"], p["chunk_size"])
        # The batch_fraction share of the active edges (at least one) with the lowest increase in deviance,
        # removed together without crossing the next checkpoint; first-layer edges before second-layer ones.
        n_remove = min(max(1, int(p["batch_fraction"] * n_edges)), n_edges - pending[0])
        best = scores.nsmallest(n_remove, "delta").sort_values("layer")
        step += 1
        for layer, batch in best.groupby("layer"):
            remove_edges(model, int(layer), list(zip(batch["i"].astype(int), batch["j"].astype(int))), _W["X_sample"])
        remove_dead_nodes(model, _W["X_sample"])
        n_edges = structure(model)["n_edges"]
        order += [{
            "seed": seed, "step": step, "layer": int(r.layer), "i": int(r.i), "j": int(r.j),
            "edge": f"{names[int(r.i)]} -> {target(int(r.j))}" if r.layer == 0 else f"h{int(r.i)} -> output",
            "deviance_train_before": base, "deviance_train_after": float(r.deviance),
            "delta": float(r.delta), "n_edges_after": n_edges,
        } for r in best.itertuples()]
    return {"rows": rows, "states": states, "history": hist, "order": order}


def run_job(method: str, seed: int, point: float | int | None = None) -> dict:
    """One job of a path (in a worker process): the whole ``dev`` path of a seed, or one ``attr`` point."""
    return job_dev(seed) if method == "dev" else job_attr(seed, point)


def path_cache(cfg: dict, source: str, method: str, seed: int, point: float | int | None = None) -> Path:
    """Cache file of a job of a path (keyed by the threshold value or the number of edges)."""
    name = source_name(cfg, source)
    if method == "dev":
        file = f"{name}_dev_s{seed}.pt"
    elif attr_by_edges(cfg["pruning"][source]["attr"]):
        file = f"{name}_attr_s{seed}_k{int(point)}.pt"
    else:
        file = f"{name}_attr_s{seed}_th{point:g}.pt"
    return output_dirs(cfg)["models"] / file


def path_fingerprint(cfg: dict, source: str) -> dict:
    """Settings that determine the paths of ``source``: the fits and the pruning settings (not the selection)."""
    p = cfg["pruning"]
    return {"fits": kan_mod.fit_fingerprint(cfg), "sample": [p["sample_size"], p["sample_seed"]],
            "finetune": without(p["finetune"]), "torch_threads": p["torch_threads"],
            "source": without(p[source], "selection")}


def run_paths(cfg: dict, source: str) -> dict[str, pd.DataFrame]:
    """Run (or load from the cache) every job of both paths and return the path tables.

    Returns ``path_attr`` and ``path_dev`` (one row per seed and point), ``order``
    (every greedy removal of the ``dev`` path) and ``history`` (fine-tuning).
    """
    a = cfg["pruning"][source]["attr"]
    n_edges = structure(kan_mod.load_fit(cfg, source, cfg["seeds"][0])[0])["n_edges"]
    points = attr_points(a, n_edges)
    # The dev jobs (the longest) first, so that the other workers run the attr jobs meanwhile.
    jobs = [("dev", s, None) for s in cfg["seeds"]] + [("attr", s, k) for s in cfg["seeds"] for k in points]
    p = cfg["pruning"]
    results = run_parallel(run_job, jobs, [path_cache(cfg, source, *j) for j in jobs], p["n_workers"],
                           initializer=init_worker, initargs=(cfg, source),
                           fingerprint=path_fingerprint(cfg, source))
    rows = [r for res in results for r in res["rows"]]
    df = pd.DataFrame(rows)
    attr = df["method"] == "attr"
    param = path_param(a, "attr")
    df.loc[attr, "step"] = df.loc[attr, param].map({k: step for step, k in enumerate(points)})
    out = {f"path_{m}": df[df["method"] == m].sort_values(["seed", "step"]).dropna(axis=1, how="all")
           for m in METHODS}
    out["order"] = pd.DataFrame([o for res in results for o in res["order"]]).sort_values(["seed", "step"])
    out["history"] = pd.DataFrame([h for res in results for h in res["history"]])
    return out


# --------------------------------------------------------------------------- selection


def reference(cfg: dict, source: str) -> tuple[float, float]:
    """Mean and s.d. over the seeds of the validation deviance of the unpruned model."""
    name = cfg["kan"]["models"][source]["name"]
    m = pd.read_csv(output_dirs(cfg)["tables"] / f"{name}_metrics.csv")
    val = m.loc[m["split"] == "val", "poisson_deviance"]
    return float(val.mean()), float(val.std(ddof=1))


def secondary_reference(cfg: dict, source: str) -> float | None:
    """Mean validation deviance of the model of ``selection.secondary`` (``GLM2``), if any."""
    variant = cfg["pruning"][source]["selection"].get("secondary")
    if variant is None:
        return None
    m = pd.read_csv(output_dirs(cfg)["tables"] / "glm_metrics.csv")
    val = m.loc[(m["split"] == "val") & (m["variant"] == variant), "poisson_deviance"]
    if val.empty:
        raise RuntimeError(f"No validation deviance of {variant}: run notebooks/01_glm_gam.ipynb first.")
    return float(val.mean())


def bootstrap_tolerance(cfg: dict, source: str, paths: dict[str, pd.DataFrame], tensors: dict) -> pd.DataFrame:
    """Bootstrap s.e. (validation) of the mean deviance difference between each point and the unpruned model.

    For each point, the per-policy differences of unit deviances (pruned model
    minus unpruned model of the same seed) are averaged over the seeds; their
    exposure-weighted mean is resampled over the validation policies, with the
    same resamples for every point.
    """
    a = cfg["pruning"][source]["attr"]
    X, y, v = tensors["X"]["val"], tensors["y"]["val"].numpy(), tensors["v"]["val"].numpy()
    seeds = cfg["seeds"]
    points = [(m, p) for m in METHODS for p in sorted(paths[f"path_{m}"][path_param(a, m)].unique())]
    diff = np.zeros((len(points), len(v)))
    for seed in seeds:
        model, _ = kan_mod.load_fit(cfg, source, seed)
        base = poisson_deviance_by_policy(y, v, kan_mod.predict_frequency(model, X))
        dev = load_path_result(cfg, source, "dev", seed)
        for r, (m, point) in enumerate(points):
            key = float(point) if path_param(a, m) == "edge_th" else int(point)
            res = dev if m == "dev" else load_path_result(cfg, source, m, seed, key)
            model, _ = kan_mod.load_fit(cfg, source, seed)
            model.load_state_dict(res["states"][key])
            pred = poisson_deviance_by_policy(y, v, kan_mod.predict_frequency(model, X))
            diff[r] += (pred - base) / len(seeds)
        log.info("Bootstrap tolerance: validation deviances of seed %d done", seed)
    boot = cfg["pruning"][source]["selection"]["bootstrap"]
    se = bootstrap_se_of_differences(diff, v, n_boot=boot["n_boot"], seed=boot["seed"])
    out = pd.DataFrame(points, columns=["method", "path_param"])
    out["deviance_diff_boot"] = diff.sum(1) / v.sum()
    out["tolerance"] = se
    return out


def select_points(
    paths: dict[str, pd.DataFrame],
    params: dict[str, str],
    ref_mean: float,
    ref_sd: float,
    rule: str,
    tol: pd.DataFrame | None = None,
    secondary_ref: float | None = None,
) -> pd.DataFrame:
    """Aggregate the paths over the seeds and flag the retained (and secondary) point of each criterion.

    ``params`` gives the column that indexes the path of each method. Eligible:
    mean validation deviance at most ``ref_mean + ref_sd`` (``one_sd``) or
    ``ref_mean + tolerance`` of the point (``one_se_bootstrap``, ``tol`` from
    :func:`bootstrap_tolerance`). Retained: the eligible point with the fewest
    edges (ties: the larger threshold, or the smaller number of edges). Secondary
    (reported only): the same rule with ``secondary_ref`` and no tolerance.
    """
    frames = []
    for m in METHODS:
        path = paths[f"path_{m}"]
        param = params[m]
        agg = path.groupby(param).agg(
            deviance_val_mean=("deviance_val", "mean"),
            deviance_val_std=("deviance_val", "std"),
            deviance_val_pruned_mean=("deviance_val_pruned", "mean"),
            deviance_train_mean=("deviance_train", "mean"),
            n_edges_mean=("n_edges", "mean"),
            n_params_mean=("n_params", "mean"),
            n_seeds=("seed", "nunique"),
        ).reset_index().rename(columns={param: "path_param"})
        agg.insert(0, "method", m)
        if rule == "one_se_bootstrap":
            agg = agg.merge(tol[tol["method"] == m].drop(columns="method"), on="path_param", how="left")
            agg["eligible"] = agg["deviance_val_mean"] <= ref_mean + agg["tolerance"]
        elif rule == "one_sd":
            agg["eligible"] = agg["deviance_val_mean"] <= ref_mean + ref_sd
        else:
            raise ValueError(f"Unknown selection rule: {rule!r}")
        tie = -agg["path_param"] if param == "edge_th" else agg["path_param"]
        best = agg[agg["eligible"]].assign(_tie=tie).sort_values(["n_edges_mean", "_tie"]).index[0]
        agg["retained"] = agg.index == best
        if secondary_ref is not None:
            agg["eligible_secondary"] = agg["deviance_val_mean"] <= secondary_ref
            eligible = agg[agg["eligible_secondary"]].assign(_tie=tie)
            second = eligible.sort_values(["n_edges_mean", "_tie"]).index[0] if len(eligible) else None
            agg["secondary"] = agg.index == second
        frames.append(agg)
    sel = pd.concat(frames, ignore_index=True)
    sel["rule"] = rule
    sel["reference_mean"], sel["reference_sd"] = ref_mean, ref_sd
    if secondary_ref is not None:
        sel["secondary_reference"] = secondary_ref
    return sel


def select(cfg: dict, source: str, paths: dict[str, pd.DataFrame], tol: pd.DataFrame | None = None) -> pd.DataFrame:
    """Selection of :func:`select_points` with the references and the rule of ``config.yaml``."""
    a, s = cfg["pruning"][source]["attr"], cfg["pruning"][source]["selection"]
    ref_mean, ref_sd = reference(cfg, source)
    return select_points(paths, {m: path_param(a, m) for m in METHODS}, ref_mean, ref_sd, s["rule"], tol,
                         secondary_reference(cfg, source))


def retained_point(sel: pd.DataFrame, cfg: dict, source: str, method: str) -> float | int:
    """Retained point of the path of ``method`` (an int, or a float threshold)."""
    point = sel.loc[(sel["method"] == method) & sel["retained"], "path_param"].iloc[0]
    return float(point) if path_param(cfg["pruning"][source]["attr"], method) == "edge_th" else int(point)


def secondary_point(sel: pd.DataFrame, cfg: dict, source: str, method: str) -> float | int:
    """Secondary point of the path of ``method`` (``selection.secondary``: smallest model as accurate as the GLM)."""
    flagged = sel[(sel["method"] == method) & sel["secondary"].astype(bool)] if "secondary" in sel else sel.iloc[:0]
    if flagged.empty:
        raise ValueError(f"No secondary point of {method} for {source} (selection.secondary in config.yaml).")
    point = flagged["path_param"].iloc[0]
    return float(point) if path_param(cfg["pruning"][source]["attr"], method) == "edge_th" else int(point)


NOTEBOOKS = {"KAN-additive": "04_kan_additive_pruning", "KAN-onehot": "05_kan_onehot_pruning"}


def load_path_result(cfg: dict, source: str, method: str, seed: int, point: float | int | None = None) -> dict:
    """Saved result of a job of a path; ``RuntimeError`` if it was made with other settings than ``cfg``."""
    path = path_cache(cfg, source, method, seed, point)
    notebook = f"notebooks/{NOTEBOOKS.get(source, 'the pruning notebook')}.ipynb"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run {notebook} first.")
    res = torch.load(path, weights_only=False)
    if res.get("_fingerprint") != config_fingerprint(path_fingerprint(cfg, source)):
        raise RuntimeError(f"{path.name} was computed with other settings: run {notebook} again.")
    return res


def load_pruned(cfg: dict, source: str, method: str, seed: int, point: float | int) -> kan_mod.OneHotKAN:
    """Pruned KAN of ``method`` and ``seed`` at a point of its path."""
    res = load_path_result(cfg, source, method, seed, None if method == "dev" else point)
    model, _ = kan_mod.load_fit(cfg, source, seed)
    model.load_state_dict(res["states"][point])
    return model


def load_retained(cfg: dict, source: str, method: str, seed: int) -> tuple[kan_mod.OneHotKAN, float | int]:
    """Retained pruned KAN of ``method`` and ``seed`` (selection of the pruning notebook) and its point."""
    sel_path = output_dirs(cfg)["tables"] / f"{source_name(cfg, source)}_selection.csv"
    if not sel_path.exists():
        raise FileNotFoundError(f"{sel_path} not found: run the pruning notebook of {source} first.")
    point = retained_point(pd.read_csv(sel_path), cfg, source, method)
    return load_pruned(cfg, source, method, seed, point), point


def secondary_predictions(cfg: dict, source: str, sel: pd.DataFrame, X: torch.Tensor) -> dict[str, np.ndarray]:
    """Predicted frequencies on ``X`` of the secondary point of each criterion and seed.

    The secondary point is reported, not retained, and is evaluated on the
    validation set only. Columns: ``"<variant> (<n> edges)_s<seed>"`` (or
    ``"(threshold <t>)"`` on a threshold path). A criterion whose path has no
    point as accurate as the GLM (e.g. in quick mode) is skipped with a warning.
    """
    a = cfg["pruning"][source]["attr"]
    out = {}
    for m in METHODS:
        variant = cfg["pruning"][source][m]["variant"]
        try:
            point = secondary_point(sel, cfg, source, m)
        except ValueError as err:
            log.warning("%s", err)
            continue
        label = f"threshold {point:g}" if path_param(a, m) == "edge_th" else f"{point} edges"
        for seed in cfg["seeds"]:
            model = load_pruned(cfg, source, m, seed, point)
            out[f"{variant} ({label})_s{seed}"] = kan_mod.predict_frequency(model, X)
    return out


def evaluate_retained(
    cfg: dict, source: str, sel: pd.DataFrame, paths: dict[str, pd.DataFrame], tensors: dict
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Metrics (train, validation, test) and validation / test predictions of the retained models."""
    a = cfg["pruning"][source]["attr"]
    rows, preds = [], {"val": {}, "test": {}}
    for m in METHODS:
        variant = cfg["pruning"][source][m]["variant"]
        point = retained_point(sel, cfg, source, m)
        path = paths[f"path_{m}"]
        for seed in cfg["seeds"]:
            model = load_pruned(cfg, source, m, seed, point)
            prow = path[(path["seed"] == seed) & (path[path_param(a, m)] == point)].iloc[0]
            st = structure(model)
            for split in SPLITS:
                t0 = time.perf_counter()
                freq = kan_mod.predict_frequency(model, tensors["X"][split])
                # Fit time: pruning and fine-tuning only (the fit of the unpruned model is not included).
                rows.append(metric_row(source_name(cfg, source), variant, seed, split, tensors["claims"][split],
                                       tensors["exposure"][split], freq, n_params=st["n_params"],
                                       n_edges=st["n_edges"], path_param=point, fit_time_s=prow["time_s"],
                                       predict_time_s=time.perf_counter() - t0))
                if split in preds:
                    preds[split][f"{variant}_s{seed}"] = freq
    return pd.DataFrame(rows), preds
