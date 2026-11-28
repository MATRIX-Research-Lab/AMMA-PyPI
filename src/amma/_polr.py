"""Proportional-odds logistic regression as ``MASS::polr`` fits it.

The model is ``P(Y <= k | x) = expit(zeta_k - x'beta)`` for the categories
``k = 1, ..., K - 1``.  The fit follows ``polr`` and ``polr.fit`` of MASS:
starting values from a logistic regression of the indicator ``Y > K %/% 2``,
the cutpoints parameterized by the first cutpoint and the logarithms of the
successive differences, the BFGS algorithm of ``optim`` with the analytic
gradient, the Hessian by central differences of the gradient, and the
covariance matrix of ``vcov.polr`` (the Moore-Penrose inverse of the
Hessian, transformed to the cutpoints).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._glm import GlmError, glm_fit
from ._optim import NonFiniteInitialValue, optimhess, vmmin
from ._rmath import plogis

FloatArray = NDArray[np.float64]


class PolrError(RuntimeError):
    """Conditions under which ``polr`` signals an error."""


@dataclass
class PolrFit:
    """Result of :func:`polr`.

    Attributes
    ----------
    coefficients : ndarray
        Slopes ``beta`` of the columns that were kept.
    kept : ndarray of int
        Columns of the design whose slopes were estimated (a column whose
        coefficient is not estimable in the starting logistic regression is
        dropped).
    zeta : ndarray
        Cutpoints.
    hessian : ndarray
        Hessian of the negative log-likelihood in the optimization
        parameterization.
    convergence : int
        Convergence code of ``optim``.
    """

    coefficients: FloatArray
    kept: NDArray[np.intp]
    zeta: FloatArray
    hessian: FloatArray
    convergence: int

    def vcov(self) -> FloatArray:
        """Covariance matrix of ``(beta, zeta)`` as ``vcov.polr`` computes it."""
        vc = ginv(self.hessian)
        pc = self.coefficients.size
        gamma = self.zeta
        theta = np.concatenate([[gamma[0]], np.log(np.diff(gamma))])
        a = np.eye(pc + gamma.size)
        a[pc:, pc:] = _jacobian(theta)
        return a @ vc @ a.T


def ginv(x: FloatArray, tol: float = math.sqrt(np.finfo(float).eps)) -> FloatArray:
    """Moore-Penrose inverse as ``MASS::ginv`` computes it."""
    u, d, vt = np.linalg.svd(np.asarray(x, dtype=np.float64))
    if d.size == 0:
        return np.zeros(x.shape[::-1])
    positive = d > max(tol * d[0], 0.0)
    if not np.any(positive):
        return np.zeros(x.shape[::-1])
    v = vt.T
    return v[:, positive] @ ((1.0 / d[positive])[:, None] * u[:, positive].T)


def _jacobian(theta: FloatArray) -> FloatArray:
    k = theta.size
    etheta = np.exp(theta)
    mat = np.zeros((k, k))
    mat[:, 0] = 1.0
    for i in range(1, k):
        mat[i:, i] = etheta[i]
    return mat


def _dlogis(x: FloatArray) -> FloatArray:
    x = np.abs(x)
    e = np.exp(-x)
    f = 1.0 + e
    return e / (f * f)


def polr(x: FloatArray, y: NDArray[np.intp], n_levels: int) -> PolrFit:
    """Fit the proportional-odds model with the logistic link.

    Parameters
    ----------
    x : ndarray, shape (n, p)
        Design without an intercept.
    y : ndarray of int, shape (n,)
        Categories numbered ``1, ..., K``.
    n_levels : int
        Number of categories ``K`` (at least three).

    Returns
    -------
    PolrFit

    Raises
    ------
    PolrError
        When ``polr`` signals an error: fewer than three categories, starting
        values that cannot be found, or an objective that is not finite at the
        starting values.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.intp)
    n = x.shape[0]
    if n_levels <= 2:
        raise PolrError("response must have 3 or more levels")
    q = n_levels - 1
    q1 = n_levels // 2
    y1 = (y > q1).astype(np.float64)
    design = np.column_stack([np.ones(n), x])
    try:
        start_fit = glm_fit(design, y1, "binomial")
    except GlmError as err:
        raise PolrError(str(err)) from err
    if not start_fit.converged:
        raise PolrError("attempt to find suitable starting values failed")
    coefs = start_fit.coefficients
    kept = np.arange(x.shape[1], dtype=np.intp)
    if np.any(np.isnan(coefs)):
        keep = ~np.isnan(coefs)
        kept = np.flatnonzero(keep[1:]).astype(np.intp)
        coefs = coefs[keep]
        x = x[:, kept]
    pc = x.shape[1]
    levels = np.arange(1, q + 1, dtype=np.float64) / (q + 1)
    spacing = np.log(levels / (1.0 - levels))
    gammas = -coefs[0] + spacing - spacing[q1 - 1]
    start = np.concatenate([coefs[1:], gammas])

    y1_mat = (np.arange(1, q + 1)[None, :] == y[:, None]).astype(np.float64)
    y2_mat = (np.arange(1, q + 1)[None, :] == (y - 1)[:, None]).astype(np.float64)

    def gamm_of(theta: FloatArray) -> FloatArray:
        inner = np.cumsum(np.concatenate([[theta[0]], np.exp(theta[1:])]))
        return np.concatenate([[-np.inf], inner, [np.inf]])

    def eta_of(par: FloatArray) -> FloatArray:
        return x @ par[:pc] if pc else np.zeros(n)

    def fmin(par: FloatArray) -> float:
        gamm = gamm_of(par[pc:])
        eta = eta_of(par)
        with np.errstate(invalid="ignore", over="ignore"):
            pr = plogis(np.minimum(100.0, gamm[y] - eta)) - plogis(
                np.maximum(-100.0, gamm[y - 1] - eta)
            )
            if np.all(pr > 0):
                return float(-np.sum(np.log(pr)))
        return math.inf

    def gmin(par: FloatArray) -> FloatArray:
        theta = par[pc:]
        gamm = gamm_of(theta)
        eta = eta_of(par)
        z1 = np.minimum(100.0, gamm[y] - eta)
        z2 = np.maximum(-100.0, gamm[y - 1] - eta)
        pr = plogis(z1) - plogis(z2)
        p1 = _dlogis(z1)
        p2 = _dlogis(z2)
        if not np.all(pr > 0):
            return np.full(pc + q, np.nan)
        g1 = x.T @ ((p1 - p2) / pr) if pc else np.zeros(0)
        xx = y1_mat * p1[:, None] - y2_mat * p2[:, None]
        g2 = -(xx.T @ (1.0 / pr))
        g2 = g2 @ _jacobian(theta)
        return np.concatenate([g1, g2])

    s0 = np.concatenate([start[: pc + 1], np.log(np.diff(start[pc:]))])
    try:
        res = vmmin(s0, fmin, gmin, maxit=100)
    except NonFiniteInitialValue as err:
        raise PolrError(str(err)) from err
    hessian = optimhess(res.par, gmin)
    beta = res.par[:pc].copy()
    theta = res.par[pc:]
    zeta = np.cumsum(np.concatenate([[theta[0]], np.exp(theta[1:])]))
    return PolrFit(beta, kept, zeta, hessian, res.convergence)
