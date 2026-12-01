"""Tariff factors of the pruned additive KAN and of GLM2 (Table 6 of the paper), and centered closed-form terms.

Every effect is reported as a relative frequency ``exp(g(x) - c)``, where ``g``
is the term of the rating factor on the log scale and ``c`` the
exposure-weighted mean of ``g`` over the whole training set (Section 5.2 of the
paper): a factor of 1 is the exposure-weighted geometric mean of the factor over
the training portfolio. A level of ``VehBrand`` or ``Region`` is reported
against the pooled levels of its variable.

- Additive KAN: ``g`` is the term of the input (node scale times its edge
  function), so the factors are exact ratios of predictions. The paper centered
  saved curves by interpolation, within 5e-4 of this exact constant on the log
  scale.
- GLM: ``g`` is the term of the fitted GLM, evaluated on the training values in
  original units; the brand is relative to the exposure-weighted mean of the
  coefficients of the other brands.
- Closed forms: :func:`centered_terms` writes the additive closed form as an
  intercept plus one centered term per rating factor (Section 6.4).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import sympy
import torch

from kanfreq import data
from kanfreq import kan as kan_mod
from kanfreq import pruning as kp
from kanfreq import symbolic as ks

#: Values of the continuous rating factors in the tariff table (original units; log-density for ``Density``;
#: ``Area`` 0 to 5 for A to F; ``VehGas`` 1 for diesel).
VALUES = {
    "VehAge": [0, 5, 10, 12, 13, 15, 20],
    "DrivAge": [18, 19, 25, 28, 30, 50, 70, 90],
    "BonusMalus": [50, 70, 90, 100, 125, 150],
    "VehPower": [4, 6, 8, 9, 10, 12, 15],
    "Area": [0, 2, 3, 5],
    "Density": [2, 6, 7.6, 8, 10],
    "VehGas": [0, 1],
}

#: Levels reported against the pooled levels of their variable.
LEVELS = (("VehBrand", "B12"), ("Region", "R82"))

#: Covariate of the actuarial feature set behind each rating factor.
GLM_COVARIATES = {"DrivAge": "DrivAgeGLM", "VehAge": "VehAgeGLM", "BonusMalus": "BonusMalusGLM",
                  "VehPower": "VehPowerGLM", "Density": "DensityGLM", "VehGas": "VehGas"}


def _rows(feature: str, x: Sequence[float], log_factor: np.ndarray) -> list[dict]:
    return [{"feature": feature, "x": float(a), "factor": float(np.exp(b))} for a, b in zip(x, log_factor)]


@torch.no_grad()
def kan_term(model: kan_mod.OneHotKAN, i: int, z) -> np.ndarray:
    """Term of the KAN input ``i`` of an additive KAN on the log scale, at the input values ``z`` (scaled)."""
    if kp.depth(model) != 1:
        raise ValueError("kan_term needs a KAN without hidden layer.")
    a_node, _ = kp._node_affine(model, 0)
    z = torch.as_tensor(np.asarray(z, dtype=np.float32))
    return float(a_node[0]) * kp.edge_function(model, 0, i, 0, z).double().numpy()


@torch.no_grad()
def kan_factors(model: kan_mod.OneHotKAN, tensors: dict, values: Mapping[str, Sequence[float]] = VALUES,
                levels: Sequence[tuple[str, str]] = LEVELS) -> pd.DataFrame:
    """Tariff factors of an additive KAN at ``values`` (original units), and of ``levels`` against the pooled levels.

    ``tensors`` is :func:`kanfreq.data.load_tensors` (training inputs and
    exposures, feature names, level mappings, scalers). Columns: ``feature``,
    ``x`` and ``factor``.
    """
    features, mappings, scalers = tensors["features"], tensors["mappings"], tensors["scalers"]
    z_train = model.kan_inputs(tensors["X"]["train"]).numpy()
    w = tensors["exposure"]["train"]
    rows = []
    for i, feat in enumerate(features[: tensors["n_continuous"]]):
        if feat not in values:
            continue
        x0 = np.asarray(values[feat], dtype=float)
        z0 = (x0 - scalers[feat]["mean"]) / scalers[feat]["std"] if feat in scalers else x0
        c = np.average(kan_term(model, i, z_train[:, i]), weights=w)
        rows += _rows(feat, x0, kan_term(model, i, z0) - c)
    names = kp.input_names(model, features, mappings)
    for var, lev in levels:
        g = kan_term(model, names.index(f"{var}={lev}"), [1.0, 0.0])
        rows.append({"feature": f"{var}={lev}", "x": 1.0, "factor": float(np.exp(g[0] - g[1]))})
    return pd.DataFrame(rows, columns=["feature", "x", "factor"])


def glm_term(params: Mapping[str, float], feature: str, x) -> np.ndarray:
    """Term of a rating factor (original units; log-density) in the log-frequency of a GLM of the actuarial set.

    ``params`` maps the coefficient names of statsmodels (e.g. ``DrivAgeGLM[T.18-20]``) to their estimates; the
    reference level of a factor has no coefficient (term 0). ``KeyError`` for a rating factor without a GLM term here.
    """
    x = np.asarray(x, dtype=float)
    if feature == "DrivAge":
        labels = np.asarray(pd.cut(x, data.DRIV_AGE_BINS, labels=data.DRIV_AGE_LABELS).astype(str))
        return np.array([params.get(f"DrivAgeGLM[T.{a}]", 0.0) for a in labels])
    if feature == "VehAge":
        labels = np.asarray(pd.cut(x, data.VEH_AGE_BINS, labels=data.VEH_AGE_LABELS).astype(str))
        return np.array([params.get(f"VehAgeGLM[T.{a}]", 0.0) for a in labels])
    if feature == "BonusMalus":
        return params["BonusMalusGLM"] * np.minimum(x, data.BONUS_MALUS_CAP)
    if feature == "Density":
        return params["DensityGLM"] * x
    if feature == "VehGas":
        return np.where(x > 0.5, 0.0, params.get("VehGas[T.Regular]", 0.0))
    if feature == "VehPower":
        return np.array([params.get(f"VehPowerGLM[T.{int(min(round(a), data.VEH_POWER_CAP))}]", 0.0) for a in x])
    raise KeyError(f"No GLM term for {feature}.")


def glm_factors(
    params: Mapping[str, float],
    covariates: Sequence[str],
    x_train: Mapping[str, np.ndarray],
    exposure: np.ndarray,
    brand_train: np.ndarray,
    values: Mapping[str, Sequence[float]] = VALUES,
    brand: str = "B12",
) -> pd.DataFrame:
    """Relativities of a GLM at ``values``, centered on the training set, and of ``brand`` against the other brands.

    ``x_train`` maps a rating factor to its training values in original units
    (log-density), ``brand_train`` gives the brand label of each training policy.
    Rating factors whose covariate is not in ``covariates`` are skipped.
    """
    rows = []
    for feat, x0 in values.items():
        if GLM_COVARIATES.get(feat) not in covariates:
            continue
        c = np.average(glm_term(params, feat, x_train[feat]), weights=exposure)
        rows += _rows(feat, x0, glm_term(params, feat, x0) - c)
    if "VehBrand" in covariates:
        expo = pd.Series(exposure).groupby(np.asarray(brand_train)).sum()
        others = expo.drop(brand)
        coef = np.array([params.get(f"VehBrand[T.{b}]", 0.0) for b in others.index])
        pooled = np.average(coef, weights=others.to_numpy())
        rows.append({"feature": f"VehBrand={brand}", "x": 1.0,
                     "factor": float(np.exp(params.get(f"VehBrand[T.{brand}]", 0.0) - pooled))})
    return pd.DataFrame(rows, columns=["feature", "x", "factor"])


def centered_terms(
    model: kan_mod.OneHotKAN,
    names: Sequence[str],
    scalers: Mapping[str, Mapping[str, float]],
    transforms: Mapping[str, str] | None,
    X_train: torch.Tensor,
    weights: np.ndarray,
    n_significant: int | None = None,
) -> dict:
    """Closed form of an additive symbolic KAN as ``beta0 + sum_k g_k(x_k)``, each term centered on the training set.

    Each term of :func:`kanfreq.symbolic.additive_terms` has a zero
    exposure-weighted mean over ``X_train``; ``beta0`` absorbs the constants.
    With ``n_significant``, the terms (linear ones expanded) and ``beta0`` are
    rounded to that number of significant digits. Returns ``terms``, ``beta0``,
    ``symbols`` and ``functions`` (library function of each term).
    """
    at = ks.additive_terms(model, names, scalers, transforms)
    values = ks.formula_inputs(model, X_train, names, scalers, transforms)
    sym = model.kan.symbolic_fun[0]
    functions = {names[i]: sym.funs_name[j][i] for _, i, j in ks.symbolic_edges(model)}
    terms, beta0 = {}, at["constant"]
    for name, g in at["terms"].items():
        s = at["symbols"][name]
        term = np.broadcast_to(sympy.lambdify(s, g, "numpy")(values[:, names.index(name)]), (len(values),))
        mean = float(np.average(term, weights=weights))
        terms[name] = g - mean
        beta0 += mean
    if n_significant is not None:
        terms = {k: ks.round_significant(sympy.expand(g) if functions[k] == "x" else g, n_significant)
                 for k, g in terms.items()}
        beta0 = float(f"{beta0:.{n_significant}g}")
    return {"terms": terms, "beta0": beta0, "symbols": at["symbols"], "functions": functions}


def closed_form_factors(ct: dict, values: Mapping[str, Sequence[float]] = VALUES,
                        levels: Sequence[tuple[str, str]] = LEVELS,
                        transforms: Mapping[str, str] | None = None) -> pd.DataFrame:
    """Tariff factors ``exp(g_k(x))`` of the centered terms of :func:`centered_terms` at ``values``, and of ``levels``.

    A rating factor entering through its logarithm (``transforms``, e.g. the density)
    is given by its log in ``values``, as in :data:`VALUES`.
    """
    transforms = transforms or {}
    rows = []
    for feat, x0 in values.items():
        if feat not in ct["terms"]:
            continue
        f = sympy.lambdify(ct["symbols"][feat], ct["terms"][feat], "numpy")
        x0 = np.asarray(x0, dtype=float)
        arg = np.exp(x0) if transforms.get(feat) == "log" else x0
        rows += _rows(feat, x0, np.broadcast_to(f(arg), x0.shape))
    for var, lev in levels:
        name = f"{var}={lev}"
        if name in ct["terms"]:
            f = sympy.lambdify(ct["symbols"][name], ct["terms"][name], "numpy")
            rows.append({"feature": name, "x": 1.0, "factor": float(np.exp(f(1.0) - f(0.0)))})
    return pd.DataFrame(rows, columns=["feature", "x", "factor"])


def tariff_summary(factors: pd.DataFrame) -> pd.DataFrame:
    """Mean, minimum and maximum over the seeds of the factors (``model``, ``seed``, ``feature``, ``x``, ``factor``),
    one row per rating factor and value, in the order of the table."""
    order = {f: k for k, f in enumerate([*VALUES, *(f"{v}={lev}" for v, lev in LEVELS)])}
    s = factors.groupby(["model", "feature", "x"])["factor"].agg(["mean", "min", "max"]).unstack("model")
    s.columns = [f"{model}_{stat}" for stat, model in s.columns]
    s = s.reset_index()
    s = s.assign(_o=s["feature"].map(order).fillna(len(order))).sort_values(["_o", "x"]).drop(columns="_o")
    return s.reset_index(drop=True)
