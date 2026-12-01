"""Symbolic regression of a (pruned) KAN (:class:`kanfreq.kan.OneHotKAN`) and the symbolic jobs.

Every active edge function ``phi`` is replaced by a closed form ``c f(a x + b) + d``,
with ``f`` taken from a library of candidate functions, as in pykan's
``auto_symbolic`` (Liu et al., 2024, Section 2.5.1): for each candidate, ``(a, b)``
are found by pykan's zooming grid search and ``(c, d)`` by least squares
(``kan.utils.fit_params``) (:func:`fit_candidates`), then one candidate is chosen
per edge (:func:`apply_rule`), either by pykan's trade-off between the fit (R^2)
and the complexity of the function, or as the simplest candidate reaching a given
R^2. The model then evaluates the symbolic branch of pykan (``symbolic_fun``)
instead of the splines; its affine parameters ``(a, b, c, d)`` can be fine-tuned
like any other parameter.

Differences from pykan, to be reported:

* the edges are fitted on a fixed training subsample of their inputs, computed
  from the pruned (spline) model, rather than on the activations of the last
  forward pass; the R^2 is therefore weighted by the distribution of the data;
* the target ``y`` is standardized before the fit (and ``c, d`` rescaled after),
  so that pykan's regularization of the R^2 (``+ 1e-4`` in its denominator) does
  not penalise edges with a small output range;
* an edge whose input takes at most two values on the training set (one-hot level
  indicators, the diesel dummy) is replaced by the exact linear function through
  these values (R^2 = 1), since only they matter;
* functions with a restricted domain (``log``, ``sqrt``): a candidate is admitted
  only if its argument ``a x + b`` stays in the domain on the training range of
  the edge input widened by ``margin`` times its length on each side; when the
  model is evaluated, the argument is clamped to the domain (``log`` at
  ``LOG_FLOOR``, ``sqrt`` at 0), so that no prediction is undefined, and
  :func:`domain_violations` counts the points outside the domain;
* removed edges (pruning) stay removed; the formula is built here from the active
  edges only (pykan's ``symbolic_formula`` ignores the masks);
* the names of the functions are not part of pykan's state dict: they are saved
  with :func:`symbolic_spec` and restored with :func:`apply_spec`.
"""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import sympy
import torch
from kan.utils import SYMBOLIC_LIB, ex_round, fit_params

from kanfreq import kan as kan_mod
from kanfreq import pruning as kp
from kanfreq.data import SPLITS, load_tensors
from kanfreq.metrics import metric_row, poisson_deviance
from kanfreq.utils import configure_torch, output_dirs, run_parallel, set_seed, setup_logging, without

log = logging.getLogger(__name__)

DEFAULT_LIB = ("x", "x^2", "x^3", "exp", "tanh", "gaussian")

# Functions with a restricted domain: admissibility of the argument, and the clamped version evaluated by the model.
LOG_FLOOR = 1e-6
DOMAINS = {
    "log": (lambda u: u > 0, lambda u: torch.log(torch.clamp(u, min=LOG_FLOOR))),
    "sqrt": (lambda u: u >= 0, lambda u: torch.sqrt(torch.clamp(u, min=0.0))),
}

Edge = tuple[int, int, int]  # (layer, input node i, output node j)


def spline_edges(model: kan_mod.OneHotKAN) -> list[Edge]:
    """Active spline edges ``(layer, i, j)`` of every layer."""
    return [(layer, i, j) for layer in range(kp.depth(model)) for i, j in kp.active_edges(model, layer)]


def symbolic_edges(model: kan_mod.OneHotKAN) -> list[Edge]:
    """Active symbolic edges ``(layer, i, j)`` of every layer."""
    out = []
    for layer in range(kp.depth(model)):
        mask = model.kan.symbolic_fun[layer].mask  # (out, in)
        out += [(layer, i, j) for j, i in torch.nonzero(mask > 0).tolist()]
    return sorted(out)


def fit_edge(
    x: torch.Tensor,
    y: torch.Tensor,
    lib: Sequence[str] = DEFAULT_LIB,
    x_range: tuple[float, float] | None = None,
    a_range: tuple[float, float] = (-10.0, 10.0),
    b_range: tuple[float, float] = (-10.0, 10.0),
    grid_number: int = 101,
    iteration: int = 3,
) -> pd.DataFrame:
    """Fit ``c f(a x + b) + d`` to ``(x, y)`` for every candidate ``f`` of ``lib``.

    Returns one row per candidate with ``function``, ``a``, ``b``, ``c``, ``d``,
    ``r2`` (pykan's squared correlation of ``f(a x + b)`` with ``y``),
    ``complexity`` (pykan's complexity of ``f``) and ``valid`` (``False`` for a
    function of :data:`DOMAINS` whose argument leaves the domain on ``x_range``,
    by default the range of ``x``).
    """
    x, y = x.detach().float(), y.detach().float()
    y_mean, y_sd = float(y.mean()), float(y.std())
    scale = y_sd if y_sd > 0 else 1.0
    z = (y - y_mean) / scale
    rows = []
    for name in lib:
        fun, _, complexity, _ = SYMBOLIC_LIB[name]
        params, r2 = fit_params(x, z, fun, a_range=a_range, b_range=b_range, grid_number=grid_number,
                                iteration=iteration, verbose=False)
        a, b, c, d = (float(p) for p in params)
        valid = bool(np.isfinite(float(r2)))
        if name in DOMAINS:
            lo, hi = x_range if x_range is not None else (float(x.min()), float(x.max()))
            u = a * torch.linspace(lo, hi, 201) + b
            valid = valid and bool(DOMAINS[name][0](u).all())
        rows.append({"function": name, "a": a, "b": b, "c": c * scale, "d": d * scale + y_mean,
                     "r2": float(r2), "complexity": complexity, "valid": valid})
    return pd.DataFrame(rows)


def choose(candidates: pd.DataFrame, weight_simple: float = 0.8, r2_threshold: float | None = None) -> pd.Series:
    """Candidate chosen for an edge, among the valid ones.

    By default pykan's rule (``suggest_symbolic``): minimize
    ``w * complexity + (1 - w) * log2(1 + 1e-5 - r2)``; the higher
    ``weight_simple`` (``w``), the more simple functions are preferred. With
    ``r2_threshold``: the simplest candidate (lowest complexity, then highest
    R^2) whose R^2 reaches the threshold, else the candidate with the highest R^2.
    """
    if "valid" in candidates:
        candidates = candidates[candidates["valid"].astype(bool)]
    if r2_threshold is not None:
        ok = candidates[candidates["r2"] >= r2_threshold]
        if len(ok):
            return ok.sort_values(["complexity", "r2"], ascending=[True, False]).iloc[0]
        return candidates.loc[candidates["r2"].idxmax()]
    r2 = candidates["r2"].clip(upper=1.0)
    loss = weight_simple * candidates["complexity"] + (1 - weight_simple) * np.log2(1 + 1e-5 - r2)
    return candidates.loc[loss.idxmin()]


def _set_function(model: kan_mod.OneHotKAN, layer: int, i: int, j: int, name: str) -> None:
    # pykan's function of the library, with the clamped version for a function with a restricted domain.
    sym = model.kan.symbolic_fun[layer]
    sym.fix_symbolic(i, j, name, verbose=False)
    if name in DOMAINS:
        sym.funs[j][i] = DOMAINS[name][1]
    model.kan.symbolic_enabled = True


def set_symbolic(model: kan_mod.OneHotKAN, layer: int, i: int, j: int, name: str,
                 params: Sequence[float]) -> None:
    """Replace the edge ``(layer, i, j)`` by ``c f(a x + b) + d`` (``params = (a, b, c, d)``)."""
    _set_function(model, layer, i, j, name)
    sym = model.kan.symbolic_fun[layer]
    with torch.no_grad():
        sym.affine[j, i] = torch.tensor([float(p) for p in params], dtype=sym.affine.dtype)
    model.kan.set_mode(layer, i, j, "s")


@torch.no_grad()
def fit_candidates(
    model: kan_mod.OneHotKAN,
    X_fit: torch.Tensor,
    X_ref: torch.Tensor,
    lib: Sequence[str] = DEFAULT_LIB,
    margin: float = 0.1,
    **fit_kwargs,
) -> pd.DataFrame:
    """Candidate symbolic fits of every active spline edge of ``model`` (not modified).

    The edges are fitted on ``X_fit`` (raw features, a training subsample). On
    ``X_ref`` (raw features, the training set): the inputs that take at most two
    values get the exact linear function through these values (a single row,
    ``exact = True``), and the range of every edge input, widened by ``margin``
    times its length on each side, is the range on which the domain of ``log``
    and ``sqrt`` is checked. ``fit_kwargs`` go to :func:`fit_edge`.

    Returns one row per edge and candidate: ``layer``, ``i``, ``j``, the columns
    of :func:`fit_edge` and ``exact``.
    """
    edges = spline_edges(model)
    acts = kp.layer_inputs(model, X_fit)
    ref = kp.layer_inputs(model, X_ref)
    lo, hi = [r.min(dim=0).values for r in ref], [r.max(dim=0).values for r in ref]
    outputs = {layer: kp.edge_outputs(model, layer, acts[layer]) for layer in range(kp.depth(model))}
    rows = []
    for layer, i, j in edges:
        values = torch.unique(ref[layer][:, i]) if layer == 0 else None
        if values is not None and len(values) <= 2:
            phi = kp.edge_function(model, layer, i, j, values)
            if len(values) == 1:  # constant input: c = 0
                c, d = 0.0, float(phi[0])
            else:
                c = float((phi[1] - phi[0]) / (values[1] - values[0]))
                d = float(phi[0] - c * values[0])
            cands = pd.DataFrame([{"function": "x", "a": 1.0, "b": 0.0, "c": c, "d": d, "r2": 1.0,
                                   "complexity": SYMBOLIC_LIB["x"][2], "valid": True, "exact": True}])
        else:
            width = float(hi[layer][i] - lo[layer][i])
            x_range = (float(lo[layer][i]) - margin * width, float(hi[layer][i]) + margin * width)
            cands = fit_edge(acts[layer][:, i], outputs[layer][:, j, i], lib, x_range, **fit_kwargs)
            cands["exact"] = False
        rows.append(cands.assign(layer=layer, i=i, j=j))
    cols = ["layer", "i", "j", "function", "a", "b", "c", "d", "r2", "complexity", "valid", "exact"]
    return pd.concat(rows, ignore_index=True)[cols]


def apply_rule(model: kan_mod.OneHotKAN, candidates: pd.DataFrame, weight_simple: float = 0.8,
               r2_threshold: float | None = None) -> pd.DataFrame:
    """Replace every edge of ``candidates`` by its chosen candidate (:func:`choose`), in place.

    Returns ``candidates`` with a ``chosen`` column.
    """
    chosen = pd.Series(False, index=candidates.index)
    for (layer, i, j), cands in candidates.groupby(["layer", "i", "j"]):
        best = cands.iloc[0] if cands["exact"].iloc[0] else choose(cands, weight_simple, r2_threshold)
        chosen[best.name] = True
        set_symbolic(model, int(layer), int(i), int(j), best["function"],
                     best[["a", "b", "c", "d"]].to_numpy(dtype=float))
    return candidates.assign(chosen=chosen)


def symbolize(
    model: kan_mod.OneHotKAN,
    X_fit: torch.Tensor,
    X_ref: torch.Tensor,
    lib: Sequence[str] = DEFAULT_LIB,
    weight_simple: float = 0.8,
    r2_threshold: float | None = None,
    margin: float = 0.1,
    **fit_kwargs,
) -> pd.DataFrame:
    """:func:`fit_candidates` then :func:`apply_rule`: every active spline edge made symbolic, in place."""
    cands = fit_candidates(model, X_fit, X_ref, lib, margin, **fit_kwargs)
    return apply_rule(model, cands, weight_simple, r2_threshold)


@torch.no_grad()
def layer_inputs(model: kan_mod.OneHotKAN, x: torch.Tensor) -> list[torch.Tensor]:
    """Inputs of every KAN layer on ``x`` (raw features), spline and symbolic branches, then the output."""
    z = model.kan_inputs(x)
    acts = [z]
    for layer in range(kp.depth(model)):
        y = model.kan.act_fun[layer](z)[0]
        if model.kan.symbolic_enabled:
            y = y + model.kan.symbolic_fun[layer](z)[0]
        a, b = kp._node_affine(model, layer)
        z = a * y + b
        acts.append(z)
    return acts


@torch.no_grad()
def domain_violations(model: kan_mod.OneHotKAN, x: torch.Tensor) -> pd.DataFrame:
    """Points of ``x`` where the argument of a ``log`` or ``sqrt`` edge leaves its domain (and is clamped).

    One row per such edge: ``layer``, ``i``, ``j``, ``function``, ``n_outside``.
    """
    acts = layer_inputs(model, x)
    rows = []
    for layer, i, j in symbolic_edges(model):
        sym = model.kan.symbolic_fun[layer]
        name = sym.funs_name[j][i]
        if name in DOMAINS:
            a, b = sym.affine[j, i, 0], sym.affine[j, i, 1]
            n_out = int((~DOMAINS[name][0](a * acts[layer][:, i] + b)).sum())
            rows.append({"layer": layer, "i": i, "j": j, "function": name, "n_outside": n_out})
    return pd.DataFrame(rows, columns=["layer", "i", "j", "function", "n_outside"])


def candidate_function(name: str, params: Sequence[float], x: torch.Tensor) -> torch.Tensor:
    """``c f(a x + b) + d`` for the function ``name`` of pykan's library (clamped as in the model, see DOMAINS)."""
    fun = DOMAINS[name][1] if name in DOMAINS else SYMBOLIC_LIB[name][0]
    a, b, c, d = (float(p) for p in params)
    return c * fun(a * x + b) + d


@torch.no_grad()
def linearity(model: kan_mod.OneHotKAN, x: torch.Tensor) -> pd.DataFrame:
    """R^2 of the best linear approximation of every symbolic edge on its inputs over ``x`` (raw features).

    A nonlinear function can be practically linear on the range of its input
    (e.g. ``c exp(a x) + d`` with ``a x`` close to zero and large ``c``); such
    edges can be written as linear functions for display at almost no cost.
    One row per symbolic edge: ``layer``, ``i``, ``j``, ``function``, ``r2_linear``
    (1 for a constant input or output).
    """
    acts = layer_inputs(model, x)
    rows = []
    for layer, i, j in symbolic_edges(model):
        sym = model.kan.symbolic_fun[layer]
        u = acts[layer][:, i].double()
        y = candidate_function(sym.funs_name[j][i], sym.affine[j, i].tolist(), u)
        if float(u.std()) == 0 or float(y.std()) == 0:
            r2 = 1.0
        else:
            r2 = float(torch.corrcoef(torch.stack([u, y]))[0, 1] ** 2)
        rows.append({"layer": layer, "i": i, "j": j, "function": sym.funs_name[j][i], "r2_linear": r2})
    return pd.DataFrame(rows, columns=["layer", "i", "j", "function", "r2_linear"])


def symbolic_spec(model: kan_mod.OneHotKAN) -> list[dict]:
    """Function names of the symbolic edges, to save next to the state dict."""
    return [{"layer": layer, "i": i, "j": j, "function": model.kan.symbolic_fun[layer].funs_name[j][i]}
            for layer, i, j in symbolic_edges(model)]


def apply_spec(model: kan_mod.OneHotKAN, spec: Sequence[Mapping], state: Mapping | None = None) -> None:
    """Restore a symbolic model: set the functions of ``spec``, then load ``state`` (affine parameters, masks)."""
    for e in spec:
        _set_function(model, e["layer"], e["i"], e["j"], e["function"])
    model.kan.symbolic_enabled = True
    if state is not None:
        model.load_state_dict(state)


def n_parameters(model: kan_mod.OneHotKAN) -> int:
    """Free parameters of a symbolic model.

    ``(a, b, c)`` per symbolic edge, one constant per hidden node with an
    incoming edge (the constants ``d`` of its edges only enter through their
    sum) and the intercept (which absorbs the constants of the output node).
    """
    edges = symbolic_edges(model)
    n_nodes = len({(layer, j) for layer, _, j in edges if layer < kp.depth(model) - 1})
    return 3 * len(edges) + n_nodes + 1


#: Free parameters of ``c f(a x + b) + d`` up to its additive constant, by function: an affine reparametrization
#: leaves the slope for ``x``, two parameters for ``x^2``, ``exp``, ``log`` and ``sqrt``, three for the others.
IDENTIFIABLE = {"x": 1, "x^2": 2, "exp": 2, "log": 2, "sqrt": 2, "x^3": 3, "tanh": 3, "gaussian": 3}


def n_identifiable_parameters(model: kan_mod.OneHotKAN) -> int:
    """Identifiable parameters of an additive symbolic KAN (no hidden layer): those of each term, plus the intercept.

    Raises ``ValueError`` for a KAN with a hidden layer, where the edges are composed.
    """
    if kp.depth(model) != 1:
        raise ValueError("n_identifiable_parameters needs a KAN without hidden layer.")
    sym = model.kan.symbolic_fun[0]
    return sum(IDENTIFIABLE[sym.funs_name[j][i]] for _, i, j in symbolic_edges(model)) + 1


def input_symbols(names: Sequence[str], scalers: Mapping[str, Mapping[str, float]],
                  transforms: Mapping[str, str] | None = None) -> tuple[list[sympy.Expr], list[sympy.Symbol]]:
    """Expressions of the KAN inputs in the original variables, and the variables.

    A scaled feature ``f`` enters as ``(f - mean) / std``; ``transforms`` maps a
    feature to the transformation applied before scaling (``"log"``, e.g. for the
    density). A level indicator ``var=level`` becomes the 0/1 symbol ``var_level``.
    """
    transforms = transforms or {}
    exprs, symbols = [], []
    for name in names:
        s = sympy.Symbol(name.replace("=", "_"))
        symbols.append(s)
        e = sympy.log(s) if transforms.get(name) == "log" else s
        if name in scalers:
            e = (e - scalers[name]["mean"]) / scalers[name]["std"]
        exprs.append(e)
    return exprs, symbols


def formula_inputs(model: kan_mod.OneHotKAN, x: torch.Tensor, names: Sequence[str],
                   scalers: Mapping[str, Mapping[str, float]],
                   transforms: Mapping[str, str] | None = None) -> np.ndarray:
    """Values of the variables of :func:`formula` (original scale) on ``x`` (raw features), one column per input."""
    transforms = transforms or {}
    z = model.kan_inputs(x).detach().double().numpy()
    out = z.copy()
    for k, name in enumerate(names):
        if name in scalers:
            out[:, k] = scalers[name]["mean"] + scalers[name]["std"] * z[:, k]
            if transforms.get(name) == "log":
                out[:, k] = np.exp(out[:, k])
    return out


def round_significant(expr: sympy.Expr, n: int) -> sympy.Expr:
    """``expr`` with every floating-point number rounded to ``n`` significant digits.

    Unlike rounding to a number of decimals (pykan's ``ex_round``), small
    coefficients are kept, e.g. the slope of ``c exp(a x + b) + d`` with a small
    ``a`` and a large ``c``.
    """
    return expr.xreplace({f: sympy.Float(f, n) for f in expr.atoms(sympy.Float)})


def additive_terms(
    model: kan_mod.OneHotKAN,
    names: Sequence[str],
    scalers: Mapping[str, Mapping[str, float]],
    transforms: Mapping[str, str] | None = None,
    n_significant: int | None = None,
) -> dict:
    """Closed form of an additive symbolic KAN (no hidden layer) as a sum of univariate terms.

    ``log lambda(x) = constant + sum_k g_k(x_k)``, with one term ``g_k`` per active
    input ``k``: the output-node scale times its edge function ``c f(a x + b) + d``,
    written in the original variable (:func:`input_symbols`). ``constant`` is the
    intercept plus the output-node bias. The split of the constants between the
    terms and ``constant`` is arbitrary (each ``g_k`` keeps its ``d``); center the
    terms for display. Returns ``terms`` (input name to expression), ``constant``
    and ``symbols`` (input name to variable). ``log`` and ``sqrt`` are written
    without their clamp (:func:`domain_violations`).
    """
    if kp.depth(model) != 1:
        raise ValueError("additive_terms needs a KAN without hidden layer.")
    x, symbols = input_symbols(names, scalers, transforms)
    sym = model.kan.symbolic_fun[0]
    a_node, b_node = kp._node_affine(model, 0)
    scale = float(a_node[0])
    terms = {}
    for _, i, j in symbolic_edges(model):
        a, b, c, d = (float(p) for p in sym.affine.detach()[j, i])
        g = scale * (c * sym.funs_sympy[j][i](a * x[i] + b) + d)
        terms[names[i]] = round_significant(g, n_significant) if n_significant is not None else g
    constant = float(model.intercept.detach()) + float(b_node[0])
    return {"terms": terms, "constant": constant, "symbols": dict(zip(names, symbols))}


def formula(
    model: kan_mod.OneHotKAN,
    names: Sequence[str],
    scalers: Mapping[str, Mapping[str, float]],
    transforms: Mapping[str, str] | None = None,
    n_digit: int | None = None,
    n_significant: int | None = None,
) -> dict:
    """Closed form of the log-frequency of a symbolic model.

    Returns ``hidden`` (one expression per layer of hidden nodes, in the original
    variables; only nodes with an active incoming edge), the log-frequency in
    terms of the last hidden layer ``h_j`` (``nested``; ``None`` without hidden
    layer) and fully expanded in the original variables (``expanded``), and the
    variables (``symbols``). ``log`` and ``sqrt`` are written without their clamp
    (see :func:`domain_violations`). For display, coefficients can be rounded to
    ``n_significant`` significant digits (:func:`round_significant`) or to
    ``n_digit`` decimals; decimal rounding can remove small but influential
    coefficients, so prefer ``n_significant``. Without rounding, the formula
    reproduces the model (evaluate it on :func:`formula_inputs`).
    """
    x, symbols = input_symbols(names, scalers, transforms)
    edges = symbolic_edges(model)
    n_layers = kp.depth(model)
    intercept = float(model.intercept.detach())

    def layer_output(layer: int, inputs: Sequence[sympy.Expr]) -> list[sympy.Expr]:
        # Value of every node fed by ``layer``: node affine map of the sum of its symbolic edges.
        sym = model.kan.symbolic_fun[layer]
        a_node, b_node = kp._node_affine(model, layer)
        out = []
        for j in range(model.kan.width_in[layer + 1]):
            node = sympy.Integer(0)
            for _, i, _ in (e for e in edges if e[0] == layer and e[2] == j):
                a, b, c, d = (float(p) for p in sym.affine.detach()[j, i])
                node += c * sym.funs_sympy[j][i](a * inputs[i] + b) + d
            out.append(float(a_node[j]) * node + float(b_node[j]))
        return out

    hidden, values = [], x
    for layer in range(n_layers - 1):
        values = layer_output(layer, values)
        fed = {j for lay, _, j in edges if lay == layer}
        hidden.append({f"h{j}": values[j] for j in sorted(fed)})
    expanded = layer_output(n_layers - 1, values)[0] + intercept
    nested = None
    if n_layers > 1:  # output as a function of the last hidden layer
        h = [sympy.Symbol(f"h{j}") for j in range(model.kan.width_in[n_layers - 1])]
        nested = layer_output(n_layers - 1, h)[0] + intercept
    if n_significant is not None:
        expanded = round_significant(expanded, n_significant)
        nested = round_significant(nested, n_significant) if nested is not None else None
        hidden = [{k: round_significant(v, n_significant) for k, v in layer.items()} for layer in hidden]
    elif n_digit is not None:
        expanded = ex_round(expanded, n_digit)
        nested = ex_round(nested, n_digit) if nested is not None else None
        hidden = [{k: ex_round(v, n_digit) for k, v in layer.items()} for layer in hidden]
    return {"hidden": hidden, "nested": nested, "expanded": expanded, "symbols": symbols}


# --------------------------------------------------------------------------- symbolic jobs (worker processes)
#
# Protocol of the paper: every active edge of each retained pruned model (one per source, criterion and seed)
# is replaced by ``c f(a x + b) + d``, with ``f`` the simplest function of the library whose R^2 reaches
# ``r2_threshold`` (else the best R^2); edges on two-valued inputs get their exact linear function. Every edge
# is made symbolic, so that the whole predictor has a closed form. The symbolic model is re-balanced and
# fine-tuned (affine parameters; kept only if the validation deviance improves). The test set is evaluated once.

RULE = "r2"

# Data of a worker process, loaded once by :func:`init_worker`.
_W: dict = {}


def variant_name(cfg: dict, src: Mapping, method: str) -> str:
    """Name of a symbolic model: ``<pruned variant or source name>-symbolic-r2``."""
    base = src.get("name") or cfg["pruning"][src["source"]][method]["variant"]
    return f"{base}-symbolic-{RULE}"


def load_symbolic_data(cfg: dict) -> dict:
    """Tensors of :func:`kanfreq.data.load_tensors` and the fitting subsample ``X_fit``."""
    out = load_tensors(cfg)
    p = cfg["symbolic"]
    rng = np.random.default_rng(p["sample_seed"])
    n = len(out["X"]["train"])
    out["X_fit"] = out["X"]["train"][np.sort(rng.choice(n, size=min(p["sample_size"], n), replace=False))]
    return out


def init_worker(cfg: dict) -> None:
    """Initializer of the worker processes: threads, determinism, log file and data."""
    configure_torch(cfg["symbolic"]["torch_threads"])
    setup_logging(cfg, "06_kan_symbolic_jobs", console=False)
    _W.clear()
    _W.update(load_symbolic_data(cfg), cfg=cfg)


def _deviance(model: kan_mod.OneHotKAN, split: str) -> float:
    return poisson_deviance(_W["y"][split].numpy(), _W["v"][split].numpy(),
                            kan_mod.predict_frequency(model, _W["X"][split]))


def input_labels(model: kan_mod.OneHotKAN, names: list[str]) -> list[list[str]]:
    """Labels of the input nodes of every layer: the KAN inputs, then ``h{j}`` for hidden nodes."""
    return [names] + [[f"h{j}" for j in range(model.kan.width_in[layer])] for layer in range(1, kp.depth(model))]


def job(source: str, method: str, seed: int) -> dict:
    """Symbolic regression and fine-tuning of the retained pruned model of ``(source, method, seed)``."""
    cfg = _W["cfg"]
    p, f = cfg["symbolic"], cfg["symbolic"]["finetune"]
    src = next(s for s in p["sources"] if s["source"] == source)
    set_seed(seed)
    spline_model, point = kp.load_retained(cfg, source, method, seed)
    args = kan_mod.load_fit(cfg, source, seed)[1]["args"]
    names = kp.input_names(spline_model, _W["features"], _W["mappings"])
    labels = input_labels(spline_model, names)
    last = kp.depth(spline_model) - 1
    st = kp.structure(spline_model)
    spline = {s: _deviance(spline_model, s) for s in ("train", "val")}
    t0 = time.perf_counter()
    cands = fit_candidates(spline_model, _W["X_fit"], _W["X"]["train"], lib=p["lib"], margin=p["domain_margin"],
                           a_range=tuple(p["a_range"]), b_range=tuple(p["b_range"]),
                           grid_number=p["grid_number"], iteration=p["iteration"])
    t_fit = time.perf_counter() - t0
    name = variant_name(cfg, src, method)
    log.info("%s seed=%d: candidates of %d edges fitted in %.0fs (%d exact linear)", name, seed,
             len(cands.groupby(["layer", "i", "j"])), t_fit, int(cands["exact"].sum()))
    common = {"variant": name, "source": source, "method": method, "rule": RULE, "seed": seed}
    model = copy.deepcopy(spline_model)
    t1 = time.perf_counter()
    table = apply_rule(model, cands, 0.8, p["r2_threshold"])
    chosen = table[table["chosen"]]
    before = copy.deepcopy(model.state_dict())
    try:
        ft = kp.finetune(model, _W["X"]["train"], _W["y"]["train"], _W["v"]["train"], _W["X"]["val"],
                         _W["y"]["val"], _W["v"]["val"], lr=f["lr"], n_epochs=f["n_epochs"],
                         patience=f["patience"], batch_size=f["batch_size"], balance=f["balance"])
        ft["diverged"] = False
    except ValueError:
        # Non-finite predictions after fine-tuning (e.g. an exp or x^3 edge whose parameters diverged): the
        # symbolic model before fine-tuning is kept, as when fine-tuning does not improve validation.
        model.load_state_dict(before)
        if f["balance"]:
            kan_mod.balance_adjustment(model, _W["X"]["train"], _W["y"]["train"], _W["v"]["train"])
        dev0 = _deviance(model, "val")
        ft = {"deviance_val_pruned": dev0, "deviance_val": dev0, "history": [], "kept_finetuned": False,
              "diverged": True}
    t_rule = time.perf_counter() - t1
    log.info("%s seed=%d: val deviance x100 spline %.4f, symbolic %.4f, retained %.4f (%s)", name, seed,
             100 * spline["val"], 100 * ft["deviance_val_pruned"], 100 * ft["deviance_val"],
             "fine-tuning diverged" if ft["diverged"] else "fine-tuned" if ft["kept_finetuned"] else "not fine-tuned")
    # Parameters of the retained (possibly fine-tuned) model, next to the initial fits.
    final = {(layer, i, j): model.kan.symbolic_fun[layer].affine.detach()[j, i].tolist()
             for layer, i, j in symbolic_edges(model)}
    edges = chosen.assign(
        input=[labels[r.layer][r.i] for r in chosen.itertuples()],
        output=["output" if r.layer == last else f"h{r.j}" for r in chosen.itertuples()],
    )
    for k, col in enumerate(("a_final", "b_final", "c_final", "d_final")):
        edges[col] = [final[(r.layer, r.i, r.j)][k] for r in edges.itertuples()]
    fml = formula(model, names, _W["scalers"], p.get("transforms"), n_significant=p["n_significant"])
    row = {
        **common, "point": point, "n_edges": st["n_edges"], "n_params_spline": st["n_params"],
        "n_params_symbolic": n_parameters(model), "deviance_train_spline": spline["train"],
        "deviance_val_spline": spline["val"], "deviance_val_symbolic": ft["deviance_val_pruned"],
        "deviance_val": ft["deviance_val"], "deviance_train": _deviance(model, "train"),
        "kept_finetuned": ft["kept_finetuned"], "finetune_diverged": ft["diverged"],
        "finetune_epochs": len(ft["history"]), "min_r2": float(chosen["r2"].min()),
        "fit_candidates_time_s": t_fit, "fit_time_s": t_fit + t_rule,
        **{f"n_{fn}": int((chosen["function"] == fn).sum()) for fn in p["lib"]},
    }
    return {
        "args": args, "row": row, "spec": symbolic_spec(model), "state": copy.deepcopy(model.state_dict()),
        "candidates": cands.assign(**common), "edges": edges.assign(**common),
        "history": [{**common, **h} for h in ft["history"]],
        "formula": {**common, "nested": str(fml["nested"]), "expanded": str(fml["expanded"]),
                    "hidden": json.dumps({k: str(v) for layer in fml["hidden"] for k, v in layer.items()})},
    }


def jobs(cfg: dict) -> list[tuple[str, str, int]]:
    """``(source, method, seed)`` of every symbolic model."""
    return [(s["source"], m, seed) for s in cfg["symbolic"]["sources"] for m in s["methods"] for seed in cfg["seeds"]]


def job_fingerprint(cfg: dict) -> dict:
    """Settings that determine the symbolic models: the seeds (the selection of the pruned models averages over
    them), the fits, the pruning paths and selection rules, and the symbolic settings."""
    return {"seeds": list(cfg["seeds"]), "fits": kan_mod.fit_fingerprint(cfg),
            "pruning": without(cfg["pruning"], "n_workers"), "symbolic": without(cfg["symbolic"], "n_workers")}


def run_jobs(cfg: dict) -> list[dict]:
    """Run (or load from the cache) every symbolic job in worker processes; results in the order of :func:`jobs`."""
    s = cfg["symbolic"]
    todo = jobs(cfg)
    return run_parallel(job, todo, [job_cache(cfg, *j) for j in todo], s["n_workers"], initializer=init_worker,
                        initargs=(cfg,), fingerprint=job_fingerprint(cfg))


def job_cache(cfg: dict, source: str, method: str, seed: int) -> Path:
    """Cache file of a symbolic job."""
    return output_dirs(cfg)["models"] / f"symbolic_{kp.source_name(cfg, source)}_{method}_s{seed}.pt"


def load_model(result: dict) -> kan_mod.OneHotKAN:
    """Symbolic model of a job result."""
    model = kan_mod.OneHotKAN(**result["args"])
    apply_spec(model, result["spec"], result["state"])
    return model


def evaluate(
    cfg: dict, results: list[dict], tensors: dict
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Metrics (train, validation, test), validation / test predictions and domain violations of the symbolic models."""
    rows, viol, preds = [], [], {"val": {}, "test": {}}
    for res in results:
        r = res["row"]
        model = load_model(res)
        identifiable = n_identifiable_parameters(model) if kp.depth(model) == 1 else np.nan
        for split in SPLITS:
            t0 = time.perf_counter()
            freq = kan_mod.predict_frequency(model, tensors["X"][split])
            pred_time = time.perf_counter() - t0
            dv = domain_violations(model, tensors["X"][split])
            viol.append(dv.assign(variant=r["variant"], seed=r["seed"], split=split))
            rows.append(metric_row("symbolic", r["variant"], r["seed"], split, tensors["claims"][split],
                                   tensors["exposure"][split], freq, n_params=r["n_params_symbolic"],
                                   n_params_identifiable=identifiable, n_edges=r["n_edges"],
                                   n_domain_violations=int(dv["n_outside"].sum()),
                                   fit_time_s=r["fit_time_s"], predict_time_s=pred_time))
            if split in preds:
                preds[split][f"{r['variant']}_s{r['seed']}"] = freq
    return pd.DataFrame(rows), preds, pd.concat(viol, ignore_index=True)
