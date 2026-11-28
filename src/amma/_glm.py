"""Iteratively reweighted least squares with the conventions of R's ``glm.fit``.

The starting values, the bounds of the inverse link, the convergence rule
``|dev - devold| / (|dev| + 0.1) < 1e-8``, the limit of 25 iterations and the
QR-based weighted least-squares step (tolerance ``1e-11``) are those of
``glm.fit``.  The working weights returned are those of the last weighted
least-squares step, which is what ``summary.glm`` uses for the covariance
matrix of the coefficients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._linalg import QR, chol2inv_from_qr, qr_coef, qr_decompose
from ._rmath import DBL_EPSILON, pchisq1_upper

FloatArray = NDArray[np.float64]

_THRESH = 30.0
_INVEPS = 1.0 / DBL_EPSILON


class GlmError(RuntimeError):
    """A condition under which ``glm.fit`` signals an error."""


def _y_log_y(y: FloatArray, mu: FloatArray) -> FloatArray:
    out = np.zeros_like(mu)
    nz = y != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out[nz] = y[nz] * np.log(y[nz] / mu[nz])
    return out


class _Binomial:
    name = "binomial"

    @staticmethod
    def mustart(y: FloatArray, weights: FloatArray) -> FloatArray:
        if np.any((y < 0) | (y > 1)):
            raise GlmError("y values must be 0 <= y <= 1")
        return (weights * y + 0.5) / (weights + 1.0)

    @staticmethod
    def linkfun(mu: FloatArray) -> FloatArray:
        return np.log(mu / (1.0 - mu))

    @staticmethod
    def linkinv(eta: FloatArray) -> FloatArray:
        with np.errstate(over="ignore"):
            tmp = np.where(
                eta < -_THRESH,
                DBL_EPSILON,
                np.where(eta > _THRESH, _INVEPS, np.exp(eta)),
            )
        return tmp / (1.0 + tmp)

    @staticmethod
    def mu_eta(eta: FloatArray) -> FloatArray:
        with np.errstate(over="ignore", invalid="ignore"):
            ex = np.exp(eta)
            opexp = 1.0 + ex
            val = ex / (opexp * opexp)
        return np.where((eta > _THRESH) | (eta < -_THRESH), DBL_EPSILON, val)

    @staticmethod
    def variance(mu: FloatArray) -> FloatArray:
        return mu * (1.0 - mu)

    @staticmethod
    def dev_resids(y: FloatArray, mu: FloatArray, wt: FloatArray) -> FloatArray:
        return 2.0 * wt * (_y_log_y(y, mu) + _y_log_y(1.0 - y, 1.0 - mu))

    @staticmethod
    def validmu(mu: FloatArray) -> bool:
        return bool(np.all(np.isfinite(mu)) and np.all((mu > 0) & (mu < 1)))


class _Poisson:
    name = "poisson"

    @staticmethod
    def mustart(y: FloatArray, weights: FloatArray) -> FloatArray:
        if np.any(y < 0):
            raise GlmError("negative values not allowed for the 'Poisson' family")
        return y + 0.1

    @staticmethod
    def linkfun(mu: FloatArray) -> FloatArray:
        return np.log(mu)

    @staticmethod
    def linkinv(eta: FloatArray) -> FloatArray:
        with np.errstate(over="ignore"):
            return np.maximum(np.exp(eta), DBL_EPSILON)

    @staticmethod
    def mu_eta(eta: FloatArray) -> FloatArray:
        with np.errstate(over="ignore"):
            return np.maximum(np.exp(eta), DBL_EPSILON)

    @staticmethod
    def variance(mu: FloatArray) -> FloatArray:
        return mu

    @staticmethod
    def dev_resids(y: FloatArray, mu: FloatArray, wt: FloatArray) -> FloatArray:
        r = mu * wt
        pos = y > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(pos, wt * (y * np.log(np.where(pos, y, 1.0) / mu) - (y - mu)), r)
        return 2.0 * r

    @staticmethod
    def validmu(mu: FloatArray) -> bool:
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))


class _Gaussian:
    name = "gaussian"

    @staticmethod
    def mustart(y: FloatArray, weights: FloatArray) -> FloatArray:
        return y.copy()

    @staticmethod
    def linkfun(mu: FloatArray) -> FloatArray:
        return mu

    @staticmethod
    def linkinv(eta: FloatArray) -> FloatArray:
        return eta

    @staticmethod
    def mu_eta(eta: FloatArray) -> FloatArray:
        return np.ones_like(eta)

    @staticmethod
    def variance(mu: FloatArray) -> FloatArray:
        return np.ones_like(mu)

    @staticmethod
    def dev_resids(y: FloatArray, mu: FloatArray, wt: FloatArray) -> FloatArray:
        return wt * (y - mu) ** 2

    @staticmethod
    def validmu(mu: FloatArray) -> bool:
        return True


_FAMILIES: dict[str, Any] = {
    "binomial": _Binomial,
    "poisson": _Poisson,
    "quasipoisson": _Poisson,
    "gaussian": _Gaussian,
}


@dataclass
class GlmFit:
    """Result of :func:`glm_fit`.

    Attributes
    ----------
    coefficients : ndarray
        Coefficients, ``NaN`` for aliased columns.
    fitted_values, linear_predictors : ndarray
        Fitted means and linear predictors (offset included).
    weights : ndarray
        Working weights of the last weighted least-squares step.
    deviance : float
        Residual deviance.
    converged : bool
        Whether the convergence rule was met within the iteration limit.
    iterations : int
        Number of iterations.
    rank : int
        Rank of the weighted design.
    qr : QR
        Decomposition of the weighted design of the last step.
    """

    coefficients: FloatArray
    fitted_values: FloatArray
    linear_predictors: FloatArray
    weights: FloatArray
    deviance: float
    converged: bool
    iterations: int
    rank: int
    qr: QR

    def covariance_unscaled(self) -> FloatArray:
        """Unscaled covariance matrix of the coefficients, ``NaN`` for aliased columns."""
        p = self.coefficients.size
        out = np.full((p, p), np.nan)
        k = self.rank
        if k > 0:
            piv = self.qr.pivot[:k]
            out[np.ix_(piv, piv)] = chol2inv_from_qr(self.qr)
        return out


def glm_fit(
    x: FloatArray,
    y: FloatArray,
    family: str,
    offset: FloatArray | None = None,
    start: FloatArray | None = None,
    epsilon: float = 1e-8,
    maxit: int = 25,
) -> GlmFit:
    """Fit a generalized linear model by iteratively reweighted least squares.

    Parameters
    ----------
    x : ndarray, shape (n, p)
        Design matrix, including the intercept column when one is wanted.
    y : ndarray, shape (n,)
        Response.
    family : {"binomial", "poisson", "quasipoisson", "gaussian"}
        Response family with its canonical link.
    offset : ndarray, optional
        Offset of the linear predictor.
    start : ndarray, optional
        Starting coefficients.
    epsilon, maxit : float, int
        Convergence tolerance and iteration limit of ``glm.control``.

    Returns
    -------
    GlmFit

    Raises
    ------
    GlmError
        Under the conditions for which ``glm.fit`` signals an error.
    """
    fam = _FAMILIES[family]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    nobs, nvars = x.shape
    weights = np.ones(nobs)
    off = np.zeros(nobs) if offset is None else np.asarray(offset, dtype=np.float64)

    mustart = fam.mustart(y, weights)
    coefold: FloatArray | None = None
    if start is not None:
        start = np.asarray(start, dtype=np.float64).copy()
        if start.size != nvars:
            raise GlmError("length of 'start' does not match the number of columns")
        coefold = start.copy()
        eta = off + x @ start
    else:
        eta = fam.linkfun(mustart)
    mu = fam.linkinv(eta)
    if not fam.validmu(mu):
        raise GlmError("cannot find valid starting values: please specify some")
    devold = float(np.sum(fam.dev_resids(y, mu, weights)))
    conv = False
    coef: FloatArray | None = None
    qr: QR | None = None
    good = np.ones(nobs, dtype=bool)
    w = np.ones(nobs)
    dev = devold
    iteration = 0
    tol = min(1e-7, epsilon / 1000.0)

    for iteration in range(1, maxit + 1):
        varmu = fam.variance(mu)
        if np.any(np.isnan(varmu)):
            raise GlmError("NAs in V(mu)")
        if np.any(varmu == 0):
            raise GlmError("0s in V(mu)")
        mu_eta_val = fam.mu_eta(eta)
        if np.any(np.isnan(mu_eta_val)):
            raise GlmError("NAs in d(mu)/d(eta)")
        good = mu_eta_val != 0
        if not np.any(good):
            conv = False
            break
        z = (eta - off)[good] + (y - mu)[good] / mu_eta_val[good]
        w = np.sqrt((weights[good] * mu_eta_val[good] ** 2) / varmu[good])
        qr = qr_decompose(x[good] * w[:, None], tol)
        fitted_coef = qr_coef(qr, z * w)
        fitted_coef = np.where(np.isnan(fitted_coef) & _aliased(qr, nvars), 0.0, fitted_coef)
        if np.any(~np.isfinite(fitted_coef)):
            conv = False
            break
        if nobs < qr.rank:
            raise GlmError("X matrix has rank exceeding the number of observations")
        start = fitted_coef
        eta = x @ start + off
        mu = fam.linkinv(eta)
        dev = float(np.sum(fam.dev_resids(y, mu, weights)))
        if not np.isfinite(dev):
            if coefold is None:
                raise GlmError(
                    "no valid set of coefficients has been found: please supply starting values"
                )
            ii = 1
            while not np.isfinite(dev):
                if ii > maxit:
                    raise GlmError("inner loop 1; cannot correct step size")
                ii += 1
                start = (start + coefold) / 2.0
                eta = x @ start + off
                mu = fam.linkinv(eta)
                dev = float(np.sum(fam.dev_resids(y, mu, weights)))
        if not fam.validmu(mu):
            if coefold is None:
                raise GlmError(
                    "no valid set of coefficients has been found: please supply starting values"
                )
            ii = 1
            while not fam.validmu(mu):
                if ii > maxit:
                    raise GlmError("inner loop 2; cannot correct step size")
                ii += 1
                start = (start + coefold) / 2.0
                eta = x @ start + off
                mu = fam.linkinv(eta)
            dev = float(np.sum(fam.dev_resids(y, mu, weights)))
        if abs(dev - devold) / (abs(dev) + 0.1) < epsilon:
            conv = True
            coef = start
            break
        devold = dev
        coef = coefold = start

    if coef is None or qr is None:
        raise GlmError("glm.fit: no coefficients were computed")
    coef = coef.copy()
    if qr.rank < nvars:
        coef[qr.pivot[qr.rank :]] = np.nan
    wt = np.zeros(nobs)
    wt[good] = w**2
    return GlmFit(
        coefficients=coef,
        fitted_values=mu,
        linear_predictors=eta,
        weights=wt,
        deviance=dev,
        converged=conv,
        iterations=iteration,
        rank=qr.rank,
        qr=qr,
    )


def _aliased(qr: QR, nvars: int) -> NDArray[np.bool_]:
    out = np.zeros(nvars, dtype=bool)
    out[qr.pivot[qr.rank :]] = True
    return out


@dataclass
class LogisticLrt:
    """Likelihood-ratio test of one coefficient of a logistic regression.

    Attributes
    ----------
    p : float
        P value of the likelihood-ratio test (one degree of freedom).
    estimate, se : float
        Coefficient of the tested column in the full model and its standard error.
    converged : bool
        Whether the full and the reduced fit both converged.
    """

    p: float
    estimate: float
    se: float
    converged: bool


def _binomial_loglik(y: FloatArray, mu: FloatArray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(y == 1.0, np.log(mu), np.log1p(-mu))
    return float(np.sum(terms))


def logistic_lrt(y: FloatArray, design: FloatArray, column: int) -> LogisticLrt:
    """Likelihood-ratio test of ``design[:, column]`` in a logistic regression.

    The full model is the logistic regression of the binary response ``y`` on
    ``design`` and the reduced model omits the tested column.  A fit that
    ``glm`` cannot compute gives missing values.
    """
    nan = float("nan")
    out = LogisticLrt(nan, nan, nan, False)
    try:
        full = glm_fit(design, y, "binomial")
        reduced = glm_fit(np.delete(design, column, axis=1), y, "binomial")
    except GlmError:
        return out
    ll_full = _binomial_loglik(y, full.fitted_values)
    ll_reduced = _binomial_loglik(y, reduced.fitted_values)
    if np.isfinite(ll_full) and np.isfinite(ll_reduced):
        stat = max(0.0, 2.0 * (ll_full - ll_reduced))
        out.p = float(pchisq1_upper(stat))
    estimate = full.coefficients[column]
    out.estimate = float(estimate)
    vc = full.covariance_unscaled()[column, column]
    if np.isfinite(vc) and vc > 0:
        out.se = float(np.sqrt(vc))
    out.converged = bool(full.converged and reduced.converged)
    return out
