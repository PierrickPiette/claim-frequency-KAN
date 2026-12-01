"""Poisson GLM benchmark (log link, offset ``log(exposure)``).

Follows the GLM example of the *AI Tools for Actuaries* material: ``statsmodels``
formula API on the actuarial feature set (``{split}_glm.parquet``) and drop1 analyses
with likelihood-ratio tests. Models are fitted on the training set only.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import glm
from statsmodels.genmod.generalized_linear_model import GLMResultsWrapper

log = logging.getLogger(__name__)


def make_formula(covariates: Sequence[str], target: str = "ClaimNb") -> str:
    """Patsy formula ``target ~ x1 + x2 + ...`` (``target ~ 1`` if empty)."""
    rhs = " + ".join(covariates) if covariates else "1"
    return f"{target} ~ {rhs}"


def fit_glm(
    data: pd.DataFrame,
    covariates: Sequence[str],
    target: str = "ClaimNb",
    exposure: str = "Exposure",
) -> GLMResultsWrapper:
    """Fit a Poisson GLM with log link and offset ``log(exposure)`` by IRLS.

    Categorical columns (``pandas.Categorical``) enter as treatment-coded
    factors whose first category is the reference level.
    """
    model = glm(
        make_formula(covariates, target),
        data=data,
        offset=np.log(data[exposure]),
        family=sm.families.Poisson(),
    )
    return model.fit(disp=0)


def predict_frequency(result: GLMResultsWrapper, data: pd.DataFrame) -> np.ndarray:
    """Predicted frequency ``exp(x'beta)`` (no offset, i.e. per unit of exposure)."""
    return np.asarray(result.predict(data), dtype=float)


def _lrt_row(name: str, small: GLMResultsWrapper, large: GLMResultsWrapper) -> dict:
    delta_dev = small.deviance - large.deviance
    delta_df = int(round(small.df_resid - large.df_resid))
    return {
        "variable": name,
        "df": delta_df,
        "deviance_small": small.deviance,
        "deviance_large": large.deviance,
        "lrt": delta_dev,
        "p_value": float(stats.chi2.sf(delta_dev, delta_df)),
        "aic_small": small.aic,
        "aic_large": large.aic,
    }


def drop1(
    data: pd.DataFrame,
    covariates: Sequence[str],
    full: GLMResultsWrapper | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Drop each covariate in turn from the full model (likelihood-ratio tests).

    ``deviance_small`` is the deviance of the reduced model, ``deviance_large``
    that of the full model.
    """
    full = full if full is not None else fit_glm(data, covariates, **kwargs)
    rows = []
    for var in covariates:
        reduced = fit_glm(data, [v for v in covariates if v != var], **kwargs)
        rows.append(_lrt_row(var, reduced, full))
    return pd.DataFrame(rows)


def coefficient_table(result: GLMResultsWrapper) -> pd.DataFrame:
    """Estimates, standard errors, Wald z statistics, p-values and 95% intervals."""
    ci = result.conf_int()
    return pd.DataFrame(
        {
            "estimate": result.params,
            "std_error": result.bse,
            "z": result.tvalues,
            "p_value": result.pvalues,
            "ci_lower": ci[0],
            "ci_upper": ci[1],
        }
    ).rename_axis("term").reset_index()
