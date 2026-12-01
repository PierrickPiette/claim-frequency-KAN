"""Out-of-sample metrics for claim frequency models and paired bootstrap tests.

Notation: for policy ``i``, ``N_i`` is the claim count (``ClaimNb``), ``v_i``
the exposure in policy-years and ``lambda_i`` the predicted frequency, so that
the predicted claim count is ``mu_i = v_i * lambda_i``.

All functions take *frequencies* as predictions, as returned by every model,
and the observed claim counts and exposures.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.special import xlogy


def _as_arrays(*arrays) -> list[np.ndarray]:
    out = [np.asarray(a, dtype=float) for a in arrays]
    n = len(out[0])
    if any(len(a) != n for a in out):
        raise ValueError("Inputs must have the same length.")
    return out


def poisson_deviance(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> float:
    """Exposure-weighted mean Poisson deviance.

    .. math::
        D = \\frac{2}{\\sum_i v_i} \\sum_i \\left[ \\mu_i - N_i
            + N_i \\log\\frac{N_i}{\\mu_i} \\right], \\quad \\mu_i = v_i \\lambda_i,

    with the convention ``0 log 0 = 0``. This equals
    ``sklearn.metrics.mean_poisson_deviance(N / v, lambda, sample_weight=v)``,
    the metric of the supplied examples (reported there multiplied by 100).
    """
    n, v, lam = _as_arrays(claims, exposure, freq_pred)
    if np.any(lam <= 0):
        raise ValueError("Predicted frequencies must be strictly positive.")
    mu = v * lam
    unit = mu - n + xlogy(n, n) - xlogy(n, mu)
    return float(2.0 * unit.sum() / v.sum())


def poisson_deviance_by_policy(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> np.ndarray:
    """Unit Poisson deviances ``2 [mu_i - N_i + N_i log(N_i / mu_i)]`` (for bootstrap tests)."""
    n, v, lam = _as_arrays(claims, exposure, freq_pred)
    mu = v * lam
    return 2.0 * (mu - n + xlogy(n, n) - xlogy(n, mu))


def calibration_ratio(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> float:
    """Portfolio balance: predicted over observed number of claims, ``sum(mu) / sum(N)``."""
    n, v, lam = _as_arrays(claims, exposure, freq_pred)
    return float((v * lam).sum() / n.sum())


def lorenz_curve(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ordered Lorenz curve (concentration curve) of claims against exposure.

    Policies are sorted by increasing predicted frequency; the curve gives the
    cumulative share of observed claims against the cumulative share of exposure.
    Ties in the prediction are broken by the original order (stable sort).

    Returns
    -------
    x, y : numpy.ndarray
        Cumulative exposure and claim shares, both starting at 0 and ending at 1.
    """
    n, v, lam = _as_arrays(claims, exposure, freq_pred)
    order = np.argsort(lam, kind="stable")
    x = np.concatenate([[0.0], np.cumsum(v[order]) / v.sum()])
    y = np.concatenate([[0.0], np.cumsum(n[order]) / n.sum()])
    return x, y


def gini_index(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> float:
    """Gini index of the ordered Lorenz curve, ``1 - 2 * AUC``.

    Equals 0 for a constant prediction (in expectation) and increases with the
    ability of the prediction to rank policies by risk. It is a measure of
    discrimination only and is invariant to monotone transformations of the
    prediction, hence blind to calibration.
    """
    x, y = lorenz_curve(claims, exposure, freq_pred)
    auc = np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0)  # trapezoidal rule
    return float(1.0 - 2.0 * auc)


def evaluate(
    claims: np.ndarray, exposure: np.ndarray, freq_pred: np.ndarray
) -> dict[str, float]:
    """Mean Poisson deviance, calibration ratio and Gini index in one dictionary."""
    return {
        "poisson_deviance": poisson_deviance(claims, exposure, freq_pred),
        "calibration_ratio": calibration_ratio(claims, exposure, freq_pred),
        "gini": gini_index(claims, exposure, freq_pred),
    }


def metric_row(model: str, variant: str, seed: int | None, split: str, claims, exposure, freq_pred, **extra) -> dict:
    """One row of a metrics table: identifiers, :func:`evaluate` and extra columns (parameters, times)."""
    return {"model": model, "variant": variant, "seed": seed, "split": split,
            **evaluate(claims, exposure, freq_pred), **extra}


# --------------------------------------------------------------------------- paired bootstrap
# The paired bootstrap resamples policies with replacement and recomputes the difference in
# exposure-weighted mean Poisson deviance between two models on the same resampled policies. It
# reflects the sampling uncertainty of the evaluation set only, not the variability due to training
# (seeds), which is reported separately.


def paired_bootstrap_deviance(
    claims: np.ndarray,
    exposure: np.ndarray,
    freq_a: np.ndarray,
    freq_b: np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap of ``D(a) - D(b)``, the difference in mean Poisson deviance.

    Negative values mean that model ``a`` has the lower (better) deviance.

    Returns
    -------
    dict
        ``diff`` (point estimate on the full sample), ``ci_lower`` and
        ``ci_upper`` (percentile interval at ``level``), ``se`` (bootstrap
        standard deviation) and ``p_value`` (two-sided, share of bootstrap
        differences on the other side of zero, doubled and capped at 1).
    """
    v = np.asarray(exposure, dtype=float)
    diff_unit = poisson_deviance_by_policy(claims, v, freq_a) - poisson_deviance_by_policy(
        claims, v, freq_b
    )
    point = diff_unit.sum() / v.sum()
    rng = np.random.default_rng(seed)
    n = len(v)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = diff_unit[idx].sum() / v[idx].sum()
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(boot, [alpha, 1.0 - alpha])
    side = np.mean(boot >= 0) if point < 0 else np.mean(boot <= 0)
    return {
        "diff": float(point),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "se": float(boot.std(ddof=1)),
        "p_value": float(min(1.0, 2.0 * side)),
    }


def paired_bootstrap_by_seed(
    model: pd.DataFrame,
    model_name: str,
    references: dict[str, pd.DataFrame],
    seeds: Iterable[int],
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    id_col: str = "IDpol",
    target: str = "ClaimNb",
    exposure: str = "Exposure",
) -> pd.DataFrame:
    """Paired bootstrap of a model against several references, seed by seed.

    Every frame is a prediction file with one column ``<name>_s<seed>`` per
    seed. Each comparison pairs the columns of the same seed and calls
    :func:`paired_bootstrap_deviance` with the same bootstrap ``seed``, so all
    comparisons use the same resamples. Negative differences mean that
    ``model`` has the lower (better) deviance.

    Returns
    -------
    pandas.DataFrame
        One row per reference and seed: ``reference``, ``seed`` and the outputs
        of :func:`paired_bootstrap_deviance`.

    Raises
    ------
    ValueError
        If the policies of a reference are not those of ``model``, in the same order.
    """
    ids = model[id_col].to_numpy()
    claims, expo = model[target].to_numpy(float), model[exposure].to_numpy(float)
    rows = []
    for name, ref in references.items():
        if not np.array_equal(ref[id_col].to_numpy(), ids):
            raise ValueError(f"The policies of {name} differ from those of {model_name}.")
        for s in seeds:
            res = paired_bootstrap_deviance(
                claims,
                expo,
                model[f"{model_name}_s{s}"].to_numpy(float),
                ref[f"{name}_s{s}"].to_numpy(float),
                n_boot=n_boot,
                level=level,
                seed=seed,
            )
            rows.append({"reference": name, "seed": s, **res})
    return pd.DataFrame(rows)


def bootstrap_se_of_differences(
    diff_unit: np.ndarray,
    exposure: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Bootstrap standard errors of several differences in mean Poisson deviance.

    Each row of ``diff_unit`` holds per-policy differences of unit deviances
    between two models (e.g. a pruned model minus its source model, possibly
    averaged over seeds). Every row is resampled with the same policies, and the
    resamples are those of :func:`paired_bootstrap_deviance` for the same
    ``seed``, so a single row gives its ``se``.

    Returns
    -------
    numpy.ndarray
        Bootstrap standard deviation of the exposure-weighted mean difference,
        one per row.
    """
    u = np.atleast_2d(np.asarray(diff_unit, dtype=float))
    v = np.asarray(exposure, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(v)
    boot = np.empty((n_boot, u.shape[0]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        boot[b] = (u @ w) / (v @ w)
    return boot.std(axis=0, ddof=1)
