"""Penalized Poisson GAM with P-spline smooths (log link, offset ``log(exposure)``).

Model
-----
For policy ``i`` with exposure ``v_i``,

.. math::
    \\log \\mathbb{E}[N_i] = \\log v_i + \\beta_0 + \\sum_j f_j(x_{ij})
        + \\sum_k \\gamma_k z_{ik},

where every ``f_j`` is a cubic B-spline with equally spaced knots on the
training range of feature ``j`` and a difference penalty on adjacent
coefficients (P-splines, Eilers & Marx 1996), ``z_ik`` are parametric terms
(binary indicators, factor dummies) and every smooth is centered
(``sum_i f_j(x_ij) = 0`` on the training set) for identifiability. Factors are
either unpenalized fixed effects with treatment coding, as in a GLM, or
ridge-penalized dummies of every level (a Gaussian random effect, mgcv's
``bs="re"``).

Fitting
-------
For fixed smoothing parameters ``lambda_j`` the coefficients maximize the
penalized log-likelihood ``l(beta) - 1/2 sum_j lambda_j beta' S_j beta`` by
penalized iteratively reweighted least squares (PIRLS) with step halving.

The smoothing parameters are selected by *performance iteration* (Gu 1992;
Wood 2017, section 6.3.2): at every PIRLS iteration the ``lambda_j`` minimize a
criterion of the current working linear model, then the coefficients are
updated. Two criteria are available:

* ``ubre``: the un-biased risk estimator for a known scale (Poisson, scale 1),
  ``D_w(lambda) + 2 tr(F_lambda)`` on the training set, i.e. AIC with the
  effective degrees of freedom; it uses no validation data;
* ``validation``: the mean Poisson deviance on the validation set of the
  one-step update ``beta(lambda)``, i.e. the tuning rule of the other models
  (validation used for tuning, never the test set). ``GAM-val`` uses it.

Performance iteration does not guarantee a global optimum.

Limitations: equally spaced knots (sparse tails rely on the penalty); values
outside the training range are clamped to it (constant extrapolation); the
standard errors of :meth:`PoissonGAM.term_effect` are Bayesian (``(X'WX + S)^-1``,
Wood 2017, section 6.10) and ignore the uncertainty of ``lambda``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import linalg, optimize
from scipy.interpolate import BSpline
from scipy.special import xlogy

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- bases


@dataclass
class PSpline:
    """Centered cubic P-spline basis on an equally spaced knot grid.

    Parameters
    ----------
    n_segments : int
        Number of equal intervals between the training minimum and maximum
        (the basis has ``n_segments + degree`` functions before centering).
    degree : int
        Degree of the B-splines (3 = cubic).
    diff_order : int
        Order of the difference penalty (2 penalizes departures from linearity).
    """

    n_segments: int = 20
    degree: int = 3
    diff_order: int = 2
    lo: float = field(init=False, default=np.nan)
    hi: float = field(init=False, default=np.nan)
    knots: np.ndarray = field(init=False, repr=False, default=None)
    Z: np.ndarray = field(init=False, repr=False, default=None)

    @property
    def n_basis(self) -> int:
        return self.n_segments + self.degree

    def raw_basis(self, x: np.ndarray) -> np.ndarray:
        """Uncentered B-spline basis, ``x`` clamped to the training range."""
        x = np.clip(np.asarray(x, dtype=float), self.lo, self.hi)
        return BSpline.design_matrix(x, self.knots, self.degree).toarray()

    def fit(self, x: np.ndarray) -> PSpline:
        """Set the knots on the range of ``x`` and the centering constraint."""
        x = np.asarray(x, dtype=float)
        self.lo, self.hi = float(x.min()), float(x.max())
        if not self.hi > self.lo:
            raise ValueError("A smooth needs at least two distinct values.")
        h = (self.hi - self.lo) / self.n_segments
        self.knots = self.lo + h * np.arange(-self.degree, self.n_segments + self.degree + 1)
        # Centering: sum_i f(x_i) = 0, i.e. C beta = 0 with C the column sums of B.
        # Z spans the null space of C (Wood 2017, section 5.4.1).
        c = self.raw_basis(x).sum(axis=0, keepdims=True).T
        q, _ = np.linalg.qr(c, mode="complete")
        self.Z = q[:, 1:]
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Centered basis ``B(x) Z`` (``n_basis - 1`` columns)."""
        return self.raw_basis(x) @ self.Z

    def penalty(self) -> np.ndarray:
        """Penalty matrix ``Z' D' D Z`` of the centered coefficients."""
        d = np.diff(np.eye(self.n_basis), n=self.diff_order, axis=0)
        return self.Z.T @ d.T @ d @ self.Z


# --------------------------------------------------------------------------- model


@dataclass
class Term:
    """One block of columns of the design matrix."""

    name: str
    kind: str  # "smooth", "linear", "factor", "ridge"
    columns: slice
    labels: list[str]
    basis: PSpline | None = None
    levels: list[str] | None = None
    penalty: np.ndarray | None = None  # None = unpenalized


def poisson_unit_deviance(y: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Unit deviances ``2 [mu - y + y log(y / mu)]``."""
    return 2.0 * (mu - y + xlogy(y, y) - xlogy(y, mu))


class PoissonGAM:
    """Penalized Poisson GAM (see module docstring).

    Parameters
    ----------
    smooths : mapping
        ``feature -> PSpline`` (or keyword dictionary of :class:`PSpline`).
    linear : sequence of str
        Features entering linearly, unpenalized (e.g. a binary indicator).
    factors : mapping
        ``feature -> levels`` of categorical features stored as integer codes
        ``0, ..., len(levels) - 1``.
    factor_penalty : {"none", "ridge"}
        ``none``: treatment coding, first level as reference, unpenalized;
        ``ridge``: dummies of every level with an identity penalty (one
        smoothing parameter per factor).
    criterion : {"ubre", "validation"}
        Smoothing-parameter selection (see module docstring).
    """

    def __init__(
        self,
        smooths: Mapping[str, PSpline | dict],
        linear: Sequence[str] = (),
        factors: Mapping[str, Sequence[str]] | None = None,
        factor_penalty: str = "none",
        criterion: str = "ubre",
        log_lambda_bounds: tuple[float, float] = (-12.0, 15.0),
        max_iter: int = 100,
        tol: float = 1e-8,
    ):
        if factor_penalty not in ("none", "ridge"):
            raise ValueError("factor_penalty must be 'none' or 'ridge'.")
        if criterion not in ("ubre", "validation"):
            raise ValueError("criterion must be 'ubre' or 'validation'.")
        self.smooths = {
            k: (v if isinstance(v, PSpline) else PSpline(**v)) for k, v in smooths.items()
        }
        self.linear = list(linear)
        self.factors = {k: list(v) for k, v in (factors or {}).items()}
        self.factor_penalty = factor_penalty
        self.criterion = criterion
        self.bounds = log_lambda_bounds
        self.max_iter = max_iter
        self.tol = tol

    # ------------------------------------------------------------ design
    def _build_terms(self, data: pd.DataFrame) -> None:
        terms, j = [], 1  # column 0 is the intercept
        for name in self.linear:
            terms.append(Term(name, "linear", slice(j, j + 1), [name]))
            j += 1
        for name, levels in self.factors.items():
            kept = levels[1:] if self.factor_penalty == "none" else levels
            kind = "factor" if self.factor_penalty == "none" else "ridge"
            pen = None if kind == "factor" else np.eye(len(kept))
            terms.append(
                Term(name, kind, slice(j, j + len(kept)), [f"{name}[{lev}]" for lev in kept],
                     levels=levels, penalty=pen)
            )
            j += len(kept)
        for name, basis in self.smooths.items():
            basis.fit(data[name].to_numpy())
            k = basis.n_basis - 1
            terms.append(
                Term(name, "smooth", slice(j, j + k), [f"s({name}).{i}" for i in range(k)],
                     basis=basis, penalty=basis.penalty())
            )
            j += k
        self.terms, self.n_coef = terms, j

    def design(self, data: pd.DataFrame) -> np.ndarray:
        """Design matrix (intercept first) of ``data`` with the fitted bases."""
        X = np.zeros((len(data), self.n_coef))
        X[:, 0] = 1.0
        for t in self.terms:
            x = data[t.name].to_numpy()
            if t.kind == "linear":
                X[:, t.columns] = x[:, None]
            elif t.kind in ("factor", "ridge"):
                codes = np.asarray(x, dtype=int)
                if codes.min() < 0 or codes.max() >= len(t.levels):
                    raise ValueError(f"Codes of {t.name} outside 0..{len(t.levels) - 1}.")
                first = 1 if t.kind == "factor" else 0
                for i in range(first, len(t.levels)):
                    X[:, t.columns.start + i - first] = codes == i
            else:
                X[:, t.columns] = t.basis.transform(x)
        return X

    @property
    def penalized_terms(self) -> list[Term]:
        return [t for t in self.terms if t.penalty is not None]

    def _penalty(self, lam: np.ndarray) -> np.ndarray:
        S = np.zeros((self.n_coef, self.n_coef))
        for t, l in zip(self.penalized_terms, lam):
            S[t.columns, t.columns] += l * self._S[t.name]
        return S

    # ------------------------------------------------------------ fitting
    @staticmethod
    def _working(X, y, off, beta, chunk: int = 50_000):
        """Working-model statistics ``X'WX``, ``X'Wz``, ``z'Wz`` and ``mu`` (by row chunks)."""
        eta = X @ beta + off
        mu = np.exp(eta)
        z = eta - off + (y - mu) / mu
        p = X.shape[1]
        A, b = np.zeros((p, p)), np.zeros(p)
        for s in range(0, len(y), chunk):
            Xc = X[s:s + chunk]
            Xw = Xc * mu[s:s + chunk, None]
            A += Xw.T @ Xc
            b += Xw.T @ z[s:s + chunk]
        return A, b, float(z @ (mu * z)), mu

    def _solve(self, A, b, lam):
        M = A + self._penalty(lam)
        c = linalg.cho_factor(M, lower=True, check_finite=False)
        return linalg.cho_solve(c, b, check_finite=False), c

    def _criterion_working(self, rho, A, b, zwz, Xv, yv, offv, vv):
        lam = np.exp(rho)
        try:
            beta, c = self._solve(A, b, lam)
        except linalg.LinAlgError:
            return np.inf
        # Totals, not means: the finite-difference gradients of L-BFGS-B must stay
        # above its tolerance.
        if self.criterion == "ubre":
            rss = zwz - 2.0 * beta @ b + beta @ A @ beta
            edf = np.trace(linalg.cho_solve(c, A, check_finite=False))
            return rss + 2.0 * edf
        mu = np.exp(np.clip(Xv @ beta + offv, -50, 50))
        return poisson_unit_deviance(yv, mu).sum()

    def _pirls(self, X, y, off, lam, beta):
        """PIRLS at fixed ``lam`` from ``beta`` (step halving on the penalized deviance)."""

        def pen_dev(bt):
            mu = np.exp(X @ bt + off)
            return poisson_unit_deviance(y, mu).sum() + bt @ self._penalty(lam) @ bt

        old = pen_dev(beta)
        for _ in range(self.max_iter):
            A, b, _, _ = self._working(X, y, off, beta)
            new_beta, _ = self._solve(A, b, lam)
            full_step, new, step = new_beta, pen_dev(new_beta), 1.0
            while new > old and step > 1e-4:
                step /= 2.0
                new_beta = beta + step * (full_step - beta)
                new = pen_dev(new_beta)
            converged = abs(old - new) <= self.tol * (abs(old) + 1.0)
            beta, old = new_beta, new
            if converged:
                break
        return beta

    def fit(
        self,
        data: pd.DataFrame,
        y: np.ndarray,
        exposure: np.ndarray,
        val: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None,
        lam: Sequence[float] | None = None,
    ) -> PoissonGAM:
        """Fit the GAM on ``data`` (training set).

        ``val = (data, claims, exposure)`` is required for ``criterion="validation"``.
        If ``lam`` is given, the smoothing parameters are fixed (no selection).
        """
        self._build_terms(data)
        X = self.design(data)
        y = np.asarray(y, dtype=float)
        off = np.log(np.asarray(exposure, dtype=float))
        self._n = len(y)
        # Penalties scaled to the size of X'X (Wood 2017, section 6.2.4), so that
        # one range of log(lambda) suits every term.
        A0 = (X * (y.sum() / np.exp(off).sum() * np.exp(off))[:, None]).T @ X
        self._S = {}
        for t in self.penalized_terms:
            s = t.penalty
            self._S[t.name] = s * (np.linalg.norm(A0[t.columns, t.columns]) / np.linalg.norm(s))

        Xv = yv = offv = vv = None
        if self.criterion == "validation" and lam is None:
            if val is None:
                raise ValueError("criterion='validation' needs the validation set.")
            Xv = self.design(val[0])
            yv, vv = np.asarray(val[1], float), np.asarray(val[2], float)
            offv = np.log(vv)

        beta = np.zeros(self.n_coef)
        beta[0] = np.log(y.sum() / np.exp(off).sum())
        n_pen = len(self.penalized_terms)
        rho = np.zeros(n_pen) if lam is None else np.log(np.asarray(lam, float))
        self.history_ = []
        if lam is None and n_pen:
            # Performance iteration: lambda chosen on the working model, then a Newton step.
            for it in range(self.max_iter):
                A, b, zwz, _ = self._working(X, y, off, beta)
                res = optimize.minimize(
                    self._criterion_working, rho, args=(A, b, zwz, Xv, yv, offv, vv),
                    method="L-BFGS-B", bounds=[self.bounds] * n_pen,
                    # Step 1e-4 on log(lambda): well above the rounding noise of the criterion.
                    options={"eps": 1e-4, "ftol": 1e-13, "gtol": 1e-6, "maxiter": 500},
                )
                rho_new = res.x
                beta_new, _ = self._solve(A, b, np.exp(rho_new))
                d_beta = np.max(np.abs(beta_new - beta))
                d_rho = np.max(np.abs(rho_new - rho))
                beta, rho = beta_new, rho_new
                self.history_.append({"iteration": it, "criterion": float(res.fun),
                                      "max_change_beta": float(d_beta),
                                      "max_change_log_lambda": float(d_rho)})
                log.info("GAM PI iteration %d: criterion %.6f, |d beta| %.2e, |d log lambda| %.2e",
                         it, res.fun, d_beta, d_rho)
                if d_beta < 1e-5 and d_rho < 1e-2:
                    break
            else:
                log.warning("Performance iteration did not converge in %d iterations.", self.max_iter)
        self.lam_ = np.exp(rho)
        # Final PIRLS to convergence at the selected lambda.
        self.coef_ = self._pirls(X, y, off, self.lam_, beta)
        A, _, _, mu = self._working(X, y, off, self.coef_)
        M = A + self._penalty(self.lam_)
        self.cov_ = linalg.inv(M)  # Bayesian posterior covariance (scale 1)
        F = self.cov_ @ A
        self.edf_ = np.diag(F)
        self.train_deviance_ = float(poisson_unit_deviance(y, mu).sum())
        self.aic_ = float(self.train_deviance_ + 2.0 * self.edf_.sum())  # up to a constant
        return self

    # ------------------------------------------------------------ outputs
    def predict_frequency(self, data: pd.DataFrame) -> np.ndarray:
        """Predicted frequency per unit of exposure."""
        return np.exp(self.design(data) @ self.coef_)

    def smoothing_table(self) -> pd.DataFrame:
        """Term, kind, number of coefficients, smoothing parameter and effective df."""
        lam = dict(zip([t.name for t in self.penalized_terms], self.lam_))
        rows = [{"term": "Intercept", "kind": "intercept", "n_coef": 1,
                 "lambda": np.nan, "edf": float(self.edf_[0])}]
        for t in self.terms:
            rows.append({"term": t.name, "kind": t.kind, "n_coef": t.columns.stop - t.columns.start,
                         "lambda": lam.get(t.name, np.nan), "edf": float(self.edf_[t.columns].sum())})
        return pd.DataFrame(rows)

    def term_effect(self, name: str, x: np.ndarray | None = None) -> pd.DataFrame:
        """Contribution of one term on the log scale with Bayesian pointwise s.e.

        Smooths are evaluated at ``x`` (default: 200 points on the training
        range); factors give one row per level (reference level 0 under
        treatment coding).
        """
        t = next(t for t in self.terms if t.name == name)
        if t.kind == "smooth":
            x = np.linspace(t.basis.lo, t.basis.hi, 200) if x is None else np.asarray(x, float)
            B = t.basis.transform(x)
            beta, V = self.coef_[t.columns], self.cov_[t.columns, t.columns]
            return pd.DataFrame({"feature": name, "x": x, "effect": B @ beta,
                                 "se": np.sqrt(np.einsum("ij,jk,ik->i", B, V, B))})
        if t.kind == "linear":
            x = np.array([0.0, 1.0]) if x is None else np.asarray(x, float)
            b, s = self.coef_[t.columns][0], np.sqrt(self.cov_[t.columns, t.columns][0, 0])
            return pd.DataFrame({"feature": name, "x": x, "effect": b * x, "se": s * np.abs(x)})
        first = 1 if t.kind == "factor" else 0
        eff = np.zeros(len(t.levels))
        se = np.zeros(len(t.levels))
        eff[first:] = self.coef_[t.columns]
        se[first:] = np.sqrt(np.diag(self.cov_[t.columns, t.columns]))
        return pd.DataFrame({"feature": name, "level": t.levels, "effect": eff, "se": se})

    def criterion_value(
        self,
        X: np.ndarray,
        y: np.ndarray,
        exposure: np.ndarray,
        lam: Sequence[float],
        val: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> float:
        """Exact criterion (fully converged PIRLS) at fixed ``lam``.

        ``X`` is the training design matrix (:meth:`design`) and ``val`` the
        validation ``(design, claims, exposure)``. Returns AIC / n (``ubre``) or
        the mean validation deviance (``validation``).
        """
        y = np.asarray(y, float)
        off = np.log(np.asarray(exposure, float))
        lam = np.asarray(lam, float)
        beta = self._pirls(X, y, off, lam, self.coef_.copy())
        if self.criterion == "validation":
            mu = np.exp(val[0] @ beta + np.log(val[2]))
            return float(poisson_unit_deviance(np.asarray(val[1], float), mu).sum() / np.sum(val[2]))
        A, _, _, mu = self._working(X, y, off, beta)
        edf = np.trace(linalg.solve(A + self._penalty(lam), A, assume_a="pos"))
        return float((poisson_unit_deviance(y, mu).sum() + 2.0 * edf) / len(y))
