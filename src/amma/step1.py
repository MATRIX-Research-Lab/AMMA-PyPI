"""Step 1: censored two-part taxon likelihood with a sample-specific offset.

For taxon ``j`` and sample ``i`` with design row ``D_i`` (intercept, exposure,
covariates) and sample-specific offset ``s_i``,

    presence    logit P(R_ij = 1)      = D_i' delta_j,
    abundance   log M_ij | R_ij = 1    ~ N(D_i' alpha_j + s_i, sigma_j^2),

and the abundance is observed only where it exceeds the detection threshold.
The parameter vector of a taxon is ``theta = (delta, alpha, log sigma)``.  The
offsets are estimated by alternating the taxon fits with a two-way
decomposition of the residuals of the detected counts under a linear
restriction.  The exposure coefficient of the abundance part is tested by a
likelihood-ratio test whose statistic is referred to an F distribution
(:func:`abundance_lrt_p`), provided that the coefficient is estimable from the
detected samples (:func:`abundance_estimable`).  The exposure coefficient of
the presence part is tested by the logistic regression of the detection
indicator and, on request, by a likelihood-ratio test in the taxon model.

This module corresponds to ``amma_step1.R`` of the R package AMMA.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import special

from ._glm import GlmError, glm_fit, logistic_lrt
from ._linalg import lm_fit, qr_coef, qr_decompose, solve_checked
from ._optim import NonFiniteInitialValue, optimhess, vmmin
from ._rmath import (
    _INV_SQRT_2PI,
    _LN_SQRT_2PI,
    DBL_XMIN,
    dnorm,
    pchisq1_upper,
    pf1_upper,
    plogis,
    pnorm,
    qlogis,
    r_median,
    r_quantile,
    r_sd,
    r_var,
    two_sided_normal_p,
)
from ._table import Table
from .data import AmmaData

FloatArray = NDArray[np.float64]

_PRIOR_SD = 5.0
_MAXIT = 300


# ---------------------------------------------------------------------------
# Taxon likelihood
# ---------------------------------------------------------------------------


class TaxonLikelihood:
    """Penalized negative log-likelihood of one taxon and its derivatives.

    Parameters
    ----------
    counts : ndarray, shape (n,)
        Counts of the taxon.
    design : ndarray, shape (n, q)
        Design matrix (intercept, exposure, covariates).
    offset : ndarray, shape (n,)
        Sample-specific offsets.

    Notes
    -----
    The objective is the negative log-likelihood of the censored two-part
    model plus a normal penalty with standard deviation 5 on the coefficients
    of the presence part other than the intercept.  The presence probability
    is bounded to ``[1e-10, 1 - 1e-10]`` and the probability of a zero to at
    least ``1e-300``.
    """

    def __init__(self, counts: FloatArray, design: FloatArray, offset: FloatArray) -> None:
        self.counts = np.asarray(counts, dtype=np.float64)
        self.design = np.asarray(design, dtype=np.float64)
        self.offset = np.asarray(offset, dtype=np.float64)
        self.q = self.design.shape[1]
        self.detected = self.counts > 0
        self._z0 = ~self.detected
        self._z1 = self.detected
        self._n0 = int(np.sum(self._z0))
        self._any0 = self._n0 > 0
        self._any1 = self._n0 < self.counts.size
        # Rows ordered with the samples without detection first, so that the
        # two groups are contiguous blocks of one array.
        order = np.concatenate([np.flatnonzero(self._z0), np.flatnonzero(self._z1)])
        self._ds = np.ascontiguousarray(self.design[order])
        self._d0 = self._ds[: self._n0]
        self._d1 = self._ds[self._n0 :]
        self._d0t = np.ascontiguousarray(self._d0.T)
        self._d1t = np.ascontiguousarray(self._d1.T)
        self._offs = self.offset[order]
        self._log_o = np.log(self.counts[self._z1])
        self._sum_log_o = float(np.sum(self._log_o))

    def _split(self, theta: FloatArray) -> tuple[FloatArray, FloatArray, float]:
        q = self.q
        with np.errstate(over="ignore"):
            sigma = float(np.exp(theta[2 * q]))
        return theta[:q], theta[q : 2 * q], sigma

    def _nll(self, theta: FloatArray) -> float:
        q = self.q
        n0 = self._n0
        delta = theta[:q]
        sigma = float(np.exp(theta[2 * q]))
        pi = np.minimum(np.maximum(1.0 / (1.0 + np.exp(-(self._ds @ delta))), 1e-10), 1 - 1e-10)
        mu = self._ds @ theta[q : 2 * q] + self._offs
        ll0 = 0.0
        ll1 = 0.0
        if self._any0:
            pi0 = pi[:n0]
            zero_prob = (1.0 - pi0) + pi0 * special.ndtr(-mu[:n0] / sigma)
            ll0 = float(np.sum(np.log(np.maximum(zero_prob, 1e-300))))
        if self._any1:
            z = (self._log_o - mu[n0:]) / sigma
            ll1 = float(
                np.sum(
                    np.log(pi[n0:])
                    + -(_LN_SQRT_2PI + 0.5 * z * z + float(np.log(sigma)))
                    - self._log_o
                )
            )
        pen = 0.0
        if q > 1:
            d1 = delta[1:]
            pen = float(d1 @ d1) / (2.0 * _PRIOR_SD**2)
        return -(ll0 + ll1) + pen

    def _gradient(self, theta: FloatArray) -> FloatArray:
        q = self.q
        n0 = self._n0
        delta = theta[:q]
        sigma = float(np.exp(theta[2 * q]))
        raw = 1.0 / (1.0 + np.exp(-(self._ds @ delta)))
        pi = np.minimum(np.maximum(raw, 1e-10), 1 - 1e-10)
        dpi = raw * (1.0 - raw)
        dpi[(raw <= 1e-10) | (raw >= 1 - 1e-10)] = 0.0
        mu = self._ds @ theta[q : 2 * q] + self._offs
        out = np.zeros(2 * q + 1)
        if self._any0:
            pi0 = pi[:n0]
            mu0 = mu[:n0]
            standardized = -mu0 / sigma
            p_samp = special.ndtr(standardized)
            density = _INV_SQRT_2PI * np.exp(-0.5 * standardized * standardized)
            zero_prob = np.maximum((1.0 - pi0) + pi0 * p_samp, 1e-300)
            dq_deta = -dpi[:n0] * (1.0 - p_samp)
            dq_dmu = -pi0 * density / sigma
            dq_dlog_sigma = pi0 * density * mu0 / sigma
            out[:q] -= self._d0t @ (dq_deta / zero_prob)
            out[q : 2 * q] -= self._d0t @ (dq_dmu / zero_prob)
            out[2 * q] -= float(np.sum(dq_dlog_sigma / zero_prob))
        if self._any1:
            out[:q] -= self._d1t @ (dpi[n0:] / pi[n0:])
            residual = self._log_o - mu[n0:]
            out[q : 2 * q] -= self._d1t @ (residual / sigma**2)
            out[2 * q] += float(np.sum(1.0 - residual**2 / sigma**2))
        if q > 1:
            out[1:q] += delta[1:] / _PRIOR_SD**2
        return out

    def nll(self, theta: FloatArray) -> float:
        """Penalized negative log-likelihood at ``theta``."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._nll(np.asarray(theta, dtype=np.float64))

    def gradient(self, theta: FloatArray) -> FloatArray:
        """Gradient of :meth:`nll` at ``theta``."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self._gradient(np.asarray(theta, dtype=np.float64))

    def score(self, theta: FloatArray) -> FloatArray:
        """Per-sample score of the log-likelihood (the penalty excluded).

        Returns an array of shape ``(n, 2q + 1)`` whose column sums, with the
        gradient of the penalty added, equal minus :meth:`gradient`.
        """
        theta = np.asarray(theta, dtype=np.float64)
        q = self.q
        n = self.design.shape[0]
        delta, alpha, sigma = self._split(theta)
        raw = plogis(self.design @ delta)
        pi = np.minimum(np.maximum(raw, 1e-10), 1 - 1e-10)
        dpi = raw * (1.0 - raw)
        dpi[(raw <= 1e-10) | (raw >= 1 - 1e-10)] = 0.0
        mu = self.design @ alpha + self.offset
        z0, z1 = self._z0, self._z1
        out = np.zeros((n, 2 * q + 1))
        if self._any0:
            standardized = -mu[z0] / sigma
            p_samp = pnorm(standardized)
            density = dnorm(standardized)
            zero_prob = np.maximum((1.0 - pi[z0]) + pi[z0] * p_samp, 1e-300)
            out[z0, :q] = self.design[z0] * (-dpi[z0] * (1.0 - p_samp) / zero_prob)[:, None]
            out[z0, q : 2 * q] = self.design[z0] * (-pi[z0] * density / sigma / zero_prob)[:, None]
            out[z0, 2 * q] = pi[z0] * density * mu[z0] / sigma / zero_prob
        if self._any1:
            residual = self._log_o - mu[z1]
            out[z1, :q] = self.design[z1] * (dpi[z1] / pi[z1])[:, None]
            out[z1, q : 2 * q] = self.design[z1] * (residual / sigma**2)[:, None]
            out[z1, 2 * q] = residual**2 / sigma**2 - 1.0
        return out

    def hessian(self, theta: FloatArray) -> FloatArray:
        """Hessian of :meth:`nll` by central differences of the gradient."""
        return optimhess(np.asarray(theta, dtype=np.float64), self.gradient)


# ---------------------------------------------------------------------------
# The Box-Cox scale of the abundance part
# ---------------------------------------------------------------------------


def check_boxcox_lambda(boxcox_lambda: Any) -> float:
    """Validate the Box-Cox parameter: one finite number, at least 0."""
    if (
        isinstance(boxcox_lambda, (bool, np.bool_))
        or not isinstance(boxcox_lambda, (int, float, np.integer, np.floating))
        or not math.isfinite(float(boxcox_lambda))
        or float(boxcox_lambda) < 0
    ):
        raise ValueError(
            "`boxcox_lambda` must be one finite number, at least 0 (0 is the log transformation)."
        )
    return float(boxcox_lambda)


@dataclass
class BoxCoxScale:
    """The abundance part on the Box-Cox scale ``h(x) = (x^lambda - 1) / lambda``.

    Attributes
    ----------
    lam : float
        The parameter ``lambda > 0``.
    w : ndarray, shape (n, d)
        Transformed detected values ``h(O_ij exp(-s_i))``, computed as
        ``expm1(lambda (log O_ij - s_i)) / lambda``; ``NaN`` where the count is
        zero.
    zeta : ndarray, shape (n,)
        Detection limit of every sample, ``h(exp(-s_i))``.
    log_jacobian : ndarray, shape (n, d)
        Logarithm of the Jacobian of the transformation, ``(lambda - 1) log
        O_ij - lambda s_i``, so that the likelihood is the density of the
        observed count.
    """

    lam: float
    w: FloatArray
    zeta: FloatArray
    log_jacobian: FloatArray

    def taxon(self, j: int) -> dict[str, Any]:
        """The scale of the taxon in column ``j`` (zero-based)."""
        return {
            "lam": self.lam,
            "w": self.w[:, j],
            "zeta": self.zeta,
            "log_jacobian": self.log_jacobian[:, j],
        }


def boxcox_scale(counts: FloatArray, offsets: FloatArray, lam: float) -> BoxCoxScale:
    """Transformed detected values, detection limits and Jacobian (see :class:`BoxCoxScale`)."""
    o = np.asarray(counts, dtype=np.float64)
    if o.ndim == 1:
        o = o.reshape(-1, 1)
    s = np.asarray(offsets, dtype=np.float64).reshape(-1)
    log_count = np.full(o.shape, np.nan)
    detected = o > 0
    log_count[detected] = np.log(o[detected])
    u = log_count - s[:, None]
    return BoxCoxScale(
        lam=float(lam),
        w=np.expm1(lam * u) / lam,
        zeta=np.expm1(-lam * s) / lam,
        log_jacobian=(lam - 1.0) * log_count - lam * s[:, None],
    )


def step1_scale(step1: Step1Fit, counts: FloatArray) -> BoxCoxScale | None:
    """The Box-Cox scale of a Step-1 fit, ``None`` on the log scale."""
    lam = float(getattr(step1, "boxcox_lambda", 0.0) or 0.0)
    if lam == 0:
        return None
    s = np.asarray(step1.offsets, dtype=np.float64)
    return boxcox_scale(counts, s - np.mean(s), lam)


class TransformedTaxonLikelihood(TaxonLikelihood):
    """The taxon likelihood with the abundance part on the Box-Cox scale.

    A detected sample contributes ``log pi + log phi((w - D alpha) / sigma) -
    log sigma`` plus the logarithm of the Jacobian, and an undetected sample
    ``log{(1 - pi) + pi Phi((zeta - D alpha) / sigma)}``; the mean has no
    offset.  The presence model and the penalty are those of
    :class:`TaxonLikelihood`.

    Parameters
    ----------
    counts, design, offset
        As for :class:`TaxonLikelihood`.
    transformed : dict
        ``lam``, ``w``, ``zeta`` and ``log_jacobian`` of the taxon
        (:meth:`BoxCoxScale.taxon`).
    """

    def __init__(
        self,
        counts: FloatArray,
        design: FloatArray,
        offset: FloatArray,
        transformed: dict[str, Any],
    ) -> None:
        super().__init__(counts, design, offset)
        self.transformed = transformed
        self.lam = float(transformed["lam"])
        self.w = np.asarray(transformed["w"], dtype=np.float64)
        self.zeta = np.asarray(transformed["zeta"], dtype=np.float64)
        self.log_jacobian = np.asarray(transformed["log_jacobian"], dtype=np.float64)

    def _nll(self, theta: FloatArray) -> float:
        q = self.q
        delta = theta[:q]
        sigma = float(np.exp(theta[2 * q]))
        pi = np.minimum(np.maximum(plogis(self.design @ delta), 1e-10), 1 - 1e-10)
        mu = self.design @ theta[q : 2 * q]
        z0, z1 = self._z0, self._z1
        ll0 = 0.0
        ll1 = 0.0
        if self._any0:
            p_samp = special.ndtr((self.zeta[z0] - mu[z0]) / sigma)
            ll0 = float(np.sum(np.log(np.maximum((1.0 - pi[z0]) + pi[z0] * p_samp, 1e-300))))
        if self._any1:
            z = (self.w[z1] - mu[z1]) / sigma
            ll1 = float(
                np.sum(
                    np.log(pi[z1])
                    + -(_LN_SQRT_2PI + 0.5 * z * z + float(np.log(sigma)))
                    + self.log_jacobian[z1]
                )
            )
        pen = 0.0
        if q > 1:
            d1 = delta[1:]
            pen = float(d1 @ d1) / (2.0 * _PRIOR_SD**2)
        return -(ll0 + ll1) + pen

    def _gradient(self, theta: FloatArray) -> FloatArray:
        q = self.q
        grad = -np.sum(self.score(theta), axis=0)
        if q > 1:
            grad[1:q] = grad[1:q] + theta[1:q] / _PRIOR_SD**2
        return grad

    def score(self, theta: FloatArray) -> FloatArray:
        """Per-sample score of the log-likelihood on the transformed scale."""
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            return self._score(theta)

    def _score(self, theta: FloatArray) -> FloatArray:
        theta = np.asarray(theta, dtype=np.float64)
        q = self.q
        n = self.design.shape[0]
        delta, alpha, sigma_float = self._split(theta)
        sigma = np.float64(sigma_float)
        raw = plogis(self.design @ delta)
        pi = np.minimum(np.maximum(raw, 1e-10), 1 - 1e-10)
        dpi = raw * (1.0 - raw)
        dpi[(raw <= 1e-10) | (raw >= 1 - 1e-10)] = 0.0
        mu = self.design @ alpha
        z0, z1 = self._z0, self._z1
        out = np.zeros((n, 2 * q + 1))
        if self._any0:
            standardized = (self.zeta[z0] - mu[z0]) / sigma
            p_samp = pnorm(standardized)
            density = dnorm(standardized)
            zero_prob = np.maximum((1.0 - pi[z0]) + pi[z0] * p_samp, 1e-300)
            out[z0, :q] = self.design[z0] * (-dpi[z0] * (1.0 - p_samp) / zero_prob)[:, None]
            out[z0, q : 2 * q] = self.design[z0] * (-pi[z0] * density / sigma / zero_prob)[:, None]
            out[z0, 2 * q] = -pi[z0] * density * standardized / zero_prob
        if self._any1:
            residual = self.w[z1] - mu[z1]
            out[z1, :q] = self.design[z1] * (dpi[z1] / pi[z1])[:, None]
            out[z1, q : 2 * q] = self.design[z1] * (residual / sigma**2)[:, None]
            out[z1, 2 * q] = residual**2 / sigma**2 - 1.0
        return out


def _starting_value_transformed(lik: TransformedTaxonLikelihood) -> FloatArray:
    q = lik.q
    design = lik.design
    r = lik.detected.astype(np.float64)
    pos = lik.detected
    try:
        delta0 = glm_fit(design, r, "binomial").coefficients.copy()
    except GlmError:
        prevalence = min(max(float(np.mean(r)), 0.02), 0.98)
        delta0 = np.concatenate([[float(qlogis(prevalence))], np.zeros(q - 1)])
    delta0[~np.isfinite(delta0)] = 0.0
    w_pos = lik.w[pos]
    if int(np.sum(pos)) >= q:
        alpha0 = lm_fit(design[pos], w_pos).coefficients.copy()
        alpha0[~np.isfinite(alpha0)] = 0.0
        sigma0 = r_sd(w_pos - lik.zeta[pos] - design[pos] @ alpha0)
    else:
        positive = lik.counts[lik.counts > 0]
        lam = lik.lam
        start = math.expm1(lam * math.log(max(float(np.mean(positive)), 1.0))) / lam
        alpha0 = np.concatenate([[start], np.zeros(q - 1)])
        sigma0 = 1.0
    if not math.isfinite(sigma0) or sigma0 <= 0:
        sigma0 = 1.0
    return np.concatenate([delta0, alpha0, [math.log(sigma0)]])


def taxon_nll(
    theta: FloatArray, counts: FloatArray, design: FloatArray, offset: FloatArray
) -> float:
    """Penalized negative log-likelihood of one taxon (see :class:`TaxonLikelihood`)."""
    return TaxonLikelihood(counts, design, offset).nll(theta)


def taxon_nll_gradient(
    theta: FloatArray, counts: FloatArray, design: FloatArray, offset: FloatArray
) -> FloatArray:
    """Gradient of :func:`taxon_nll`."""
    return TaxonLikelihood(counts, design, offset).gradient(theta)


# ---------------------------------------------------------------------------
# Taxon fit
# ---------------------------------------------------------------------------


def starting_value(lik: TaxonLikelihood) -> FloatArray:
    """Default starting value of the taxon fit.

    The presence coefficients start at the logistic regression of the
    detection indicator on the design, the abundance coefficients at the least
    squares fit of the offset-corrected log counts of the detected samples,
    and the scale at the standard deviation of the log counts of the detected
    samples around the fitted abundance mean.
    """
    if isinstance(lik, TransformedTaxonLikelihood):
        return _starting_value_transformed(lik)
    q = lik.q
    design = lik.design
    r = lik.detected.astype(np.float64)
    pos = lik.detected
    try:
        delta0 = glm_fit(design, r, "binomial").coefficients.copy()
    except GlmError:
        prevalence = min(max(float(np.mean(r)), 0.02), 0.98)
        delta0 = np.concatenate([[float(qlogis(prevalence))], np.zeros(q - 1)])
    delta0[~np.isfinite(delta0)] = 0.0

    if int(np.sum(pos)) >= q:
        o_pos = lik._log_o
        alpha0 = lm_fit(design[pos], o_pos - lik.offset[pos]).coefficients.copy()
        alpha0[~np.isfinite(alpha0)] = 0.0
        resid = o_pos - design[pos] @ alpha0
        sigma0 = r_sd(resid)
    else:
        positive = lik.counts[lik.counts > 0]
        alpha0 = np.concatenate([[math.log(max(float(np.mean(positive)), 1.0))], np.zeros(q - 1)])
        sigma0 = 1.0
    if not math.isfinite(sigma0) or sigma0 <= 0:
        sigma0 = 1.0
    return np.concatenate([delta0, alpha0, [math.log(sigma0)]])


@dataclass
class _Optimum:
    theta: FloatArray
    value: float
    convergence: int
    hessian: FloatArray | None
    free: NDArray[np.intp]

    @property
    def loglik_pen(self) -> float:
        return -self.value


def _optimize(
    lik: TaxonLikelihood,
    theta0: FloatArray,
    fixed: int | None = None,
    hessian: bool = False,
) -> _Optimum | None:
    """Maximize the penalized likelihood from ``theta0`` by BFGS.

    ``fixed``, when given, is the index of a coordinate held at zero.
    """
    p = theta0.size
    free = np.array([i for i in range(p) if i != fixed], dtype=np.intp)
    template = theta0.copy()
    if fixed is not None:
        template[fixed] = 0.0

    def expand(par: FloatArray) -> FloatArray:
        theta = template.copy()
        theta[free] = par
        return theta

    def objective(par: FloatArray) -> float:
        return lik._nll(expand(par))

    def gradient(par: FloatArray) -> FloatArray:
        return lik._gradient(expand(par))[free]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        try:
            res = vmmin(theta0[free], objective, gradient, maxit=_MAXIT)
        except NonFiniteInitialValue:
            return None
        hess = optimhess(res.par, gradient) if hessian else None
    return _Optimum(expand(res.par), res.value, res.convergence, hess, free)


def _start_grid(theta0: FloatArray, q: int) -> list[FloatArray]:
    starts = [theta0]
    for index in (1, q + 1):
        for value in (-2.0, -1.0, 0.0, 1.0, 2.0):
            th = theta0.copy()
            th[index] = value
            starts.append(th)
    return starts


def _best_of(
    lik: TaxonLikelihood, starts: list[FloatArray], fixed: int | None = None
) -> _Optimum | None:
    best: _Optimum | None = None
    for st in starts:
        fit = _optimize(lik, st, fixed=fixed)
        if fit is not None and (best is None or fit.value < best.value):
            best = fit
    return best


def _restricted_fit(
    lik: TaxonLikelihood,
    theta_full: FloatArray,
    theta0: FloatArray,
    fixed: int,
    vary: int,
    values: tuple[float, ...],
) -> _Optimum | None:
    starts = [theta_full, theta0]
    for v in values:
        th = theta0.copy()
        th[vary] = v
        starts.append(th)
    return _best_of(lik, starts, fixed=fixed)


def _lrt_statistic(full: _Optimum | None, reduced: _Optimum | None) -> float:
    """Likelihood-ratio statistic, bounded below by zero; ``NaN`` without both fits."""
    if full is None or reduced is None:
        return float("nan")
    stat = 2.0 * (full.loglik_pen - reduced.loglik_pen)
    return stat if math.isnan(stat) else max(0.0, stat)


def _lrt_p(full: _Optimum | None, reduced: _Optimum | None) -> float:
    return float(pchisq1_upper(_lrt_statistic(full, reduced)))


def abundance_lrt_p(statistic: float, m: int, q: int) -> float:
    """P value of the likelihood-ratio statistic of the abundance exposure coefficient.

    The abundance part of a taxon detected in ``m`` samples is a normal
    regression of the ``m`` detected log counts on the ``q`` columns of the
    design.  In that regression, with ``L`` the likelihood-ratio statistic of
    one coefficient, ``(m - q) (exp(L / m) - 1)`` has the F distribution with
    1 and ``m - q`` degrees of freedom under the null hypothesis, and the
    chi-squared distribution with one degree of freedom is the limit of the
    distribution of ``L`` as ``m`` increases.  The F distribution is the
    reference distribution of the test.

    Parameters
    ----------
    statistic : float
        The likelihood-ratio statistic ``L``.
    m : int
        Number of samples in which the taxon is detected.
    q : int
        Number of columns of the design.

    Returns
    -------
    float
        ``P(F(1, m - q) >= (m - q) (exp(L / m) - 1))``, or ``NaN`` when the
        statistic is missing or ``m - q < 1``.
    """
    if math.isnan(statistic) or m - q < 1:
        return float("nan")
    with np.errstate(over="ignore"):
        scaled = (m - q) * float(np.expm1(statistic / m))
    return float(pf1_upper(scaled, m - q))


def abundance_estimable(design: FloatArray, detected: NDArray[np.bool_]) -> bool:
    """Whether the exposure coefficient of the abundance part is estimable.

    The coefficient is estimable when the design of the detected samples has
    full column rank and leaves at least one residual degree of freedom.  The
    rank is that of the QR decomposition with the limited column pivoting and
    the tolerance ``1e-7`` of R's ``qr``.  A taxon detected in one exposure
    group only is the main case in which the coefficient is not estimable.

    Parameters
    ----------
    design : ndarray, shape (n, q)
        Design matrix (intercept, exposure, covariates).
    detected : ndarray of bool, shape (n,)
        Indicator of the samples in which the taxon is detected.
    """
    pos = np.asarray(detected, dtype=bool)
    q = design.shape[1]
    return int(np.sum(pos)) > q and qr_decompose(design[pos]).rank == q


@dataclass
class TaxonFit:
    """Fit of the censored two-part model of one taxon.

    Attributes
    ----------
    ok : bool
        Whether the taxon was fitted.  A taxon detected in fewer than five
        samples, or in every sample, is not fitted.
    reason : str
        ``"ok"`` or the reason the taxon was not fitted.
    n_pos : int
        Number of samples in which the taxon is detected.
    conv : bool
        Convergence indicator of the optimizer for the full model.
    delta, alpha : ndarray
        Coefficients of the presence and abundance parts.
    sigma : float
        Scale of the abundance part.
    theta : ndarray
        The full parameter vector ``(delta, alpha, log sigma)``.
    hessian : ndarray
        Hessian of the penalized negative log-likelihood at ``theta``.
    a1_hat, delta1_hat : float
        Exposure coefficients of the abundance and presence parts.
    a1_estimable : bool
        Whether the exposure coefficient of the abundance part is estimable
        (:func:`abundance_estimable`).  When it is not, ``se_a1``, ``p_a1``,
        ``p_a1_lrt`` and ``p_a1_wald`` are missing.
    se_a1, se_delta1 : float
        Their standard errors from the inverse Hessian.
    p_a1_lrt, p_a1_wald, p_delta1_lrt, p_delta1_wald : float
        P values of the likelihood-ratio and Wald tests.  The likelihood-ratio
        statistic of the abundance part is referred to the F distribution
        (:func:`abundance_lrt_p`), and that of the presence part to the
        chi-squared distribution with one degree of freedom.
    p_a1 : float
        The likelihood-ratio P value of the abundance part, or the Wald P
        value when the likelihood-ratio one is not finite.
    loglik_full, loglik_no_abund, loglik_no_prev : float
        Maximized penalized log-likelihoods of the full and restricted models.
    """

    ok: bool
    reason: str
    n_pos: int
    conv: bool = False
    delta: FloatArray | None = None
    alpha: FloatArray | None = None
    sigma: float = float("nan")
    theta: FloatArray | None = None
    hessian: FloatArray | None = None
    a1_hat: float = float("nan")
    delta1_hat: float = float("nan")
    a1_estimable: bool = False
    se_a1: float = float("nan")
    se_delta1: float = float("nan")
    p_a1: float = float("nan")
    p_a1_lrt: float = float("nan")
    p_a1_wald: float = float("nan")
    p_delta1_wald: float = float("nan")
    p_delta1_lrt: float = float("nan")
    loglik_full: float = float("nan")
    loglik_no_abund: float = float("nan")
    loglik_no_prev: float = float("nan")


def fit_taxon(
    counts: FloatArray,
    design: FloatArray,
    offset: FloatArray,
    latent_presence_test: bool = False,
    transformed: dict[str, Any] | None = None,
) -> TaxonFit:
    """Fit the censored two-part model of one taxon.

    The full model is fitted from eleven starting values (the default
    starting value, and that value with each exposure coefficient set to
    -2, -1, 0, 1 and 2) and refitted from the best solution.  Each restricted
    model (one exposure coefficient held at zero) is fitted from six starting
    values.  When a restricted maximum exceeds the full one by more than
    ``1e-6``, the full model is refitted from that solution and the restricted
    fits are repeated, at most three times.

    The likelihood-ratio statistic of the exposure coefficient of the abundance
    part is referred to the F distribution with 1 and ``m - q`` degrees of
    freedom (:func:`abundance_lrt_p`), with ``m`` the number of detected samples
    and ``q`` the number of columns of the design.  When that coefficient is
    not estimable (:func:`abundance_estimable`), its standard error and its P
    values are missing, so that the abundance part of the taxon is neither
    screened nor tested and does not contribute to the common-shift correction;
    the presence part of the taxon is unaffected.

    Parameters
    ----------
    counts : ndarray, shape (n,)
        Counts of the taxon.
    design : ndarray, shape (n, q)
        Design matrix (intercept, exposure, covariates).
    offset : ndarray, shape (n,)
        Sample-specific offsets.
    latent_presence_test : bool
        Whether to compute the likelihood-ratio test of the exposure
        coefficient of the presence part.
    transformed : dict, optional
        The Box-Cox scale of the taxon (:meth:`BoxCoxScale.taxon`); the
        abundance part is then fitted on that scale at the fixed offsets, with
        the starting values, search, restricted fits, F reference and
        estimability rule of the log scale.

    Returns
    -------
    TaxonFit
    """
    lik = (
        TaxonLikelihood(counts, design, offset)
        if transformed is None
        else TransformedTaxonLikelihood(counts, design, offset, transformed)
    )
    q = lik.q
    n_pos = int(np.sum(lik.detected))
    if n_pos < 5 or n_pos == lik.detected.size:
        return TaxonFit(False, "not_enough_positive_or_no_zero_variation", n_pos)

    theta0 = starting_value(lik)
    i_delta1 = 1
    i_a1 = q + 1

    best = _best_of(lik, _start_grid(theta0, q))
    full = None if best is None else _optimize(lik, best.theta, hessian=True)
    if full is None:
        return TaxonFit(False, "full_fit_failed", n_pos)

    no_abund: _Optimum | None = None
    no_prev: _Optimum | None = None
    for _ in range(3):
        no_abund = _restricted_fit(
            lik, full.theta, theta0, fixed=i_a1, vary=i_delta1, values=(-4.0, -2.0, 2.0, 4.0)
        )
        if latent_presence_test:
            no_prev = _restricted_fit(
                lik, full.theta, theta0, fixed=i_delta1, vary=i_a1, values=(-2.0, -1.0, 1.0, 2.0)
            )
        restricted = [f for f in (no_abund, no_prev) if f is not None]
        if not restricted:
            break
        lowest = min(restricted, key=lambda f: f.value)
        if not (lowest.value < full.value - 1e-6):
            break
        refit = _optimize(lik, lowest.theta, hessian=True)
        if refit is None or not (refit.value < full.value):
            break
        full = refit

    theta = full.theta
    se_a1 = se_delta1 = p_a1_wald = p_delta1_wald = float("nan")
    vc = solve_checked(full.hessian) if full.hessian is not None else None
    if vc is not None:
        dg = np.diag(vc).copy()
        dg[dg < 0] = np.nan
        with np.errstate(invalid="ignore"):
            se = np.sqrt(dg)
        se_delta1 = float(se[i_delta1])
        se_a1 = float(se[i_a1])
        if math.isfinite(se_delta1) and se_delta1 > 0:
            p_delta1_wald = float(two_sided_normal_p(theta[i_delta1] / se_delta1))
        if math.isfinite(se_a1) and se_a1 > 0:
            p_a1_wald = float(two_sided_normal_p(theta[i_a1] / se_a1))

    a1_estimable = abundance_estimable(lik.design, lik.detected)
    if a1_estimable:
        p_a1_lrt = abundance_lrt_p(_lrt_statistic(full, no_abund), n_pos, q)
        p_a1 = p_a1_lrt if math.isfinite(p_a1_lrt) else p_a1_wald
    else:
        se_a1 = p_a1_wald = p_a1_lrt = p_a1 = float("nan")
    p_delta1_lrt = float("nan")
    loglik_no_prev = float("nan")
    if latent_presence_test:
        p_delta1_lrt = _lrt_p(full, no_prev)
        if no_prev is not None:
            loglik_no_prev = no_prev.loglik_pen

    return TaxonFit(
        ok=True,
        reason="ok",
        n_pos=n_pos,
        conv=full.convergence == 0,
        delta=theta[:q].copy(),
        alpha=theta[q : 2 * q].copy(),
        sigma=math.exp(theta[2 * q]),
        theta=theta.copy(),
        hessian=full.hessian,
        a1_hat=float(theta[i_a1]),
        delta1_hat=float(theta[i_delta1]),
        a1_estimable=a1_estimable,
        se_a1=se_a1,
        se_delta1=se_delta1,
        p_a1=p_a1,
        p_a1_lrt=p_a1_lrt,
        p_a1_wald=p_a1_wald,
        p_delta1_wald=p_delta1_wald,
        p_delta1_lrt=p_delta1_lrt,
        loglik_full=full.loglik_pen,
        loglik_no_abund=float("nan") if no_abund is None else no_abund.loglik_pen,
        loglik_no_prev=loglik_no_prev,
    )


# ---------------------------------------------------------------------------
# All taxa at given offsets
# ---------------------------------------------------------------------------

_TAXON_COLUMNS = (
    "a1_hat",
    "delta1_hat",
    "sigma",
    "p_a1",
    "p_a1_lrt",
    "p_a1_wald",
    "p_delta1_wald",
    "p_delta1_lrt",
    "se_a1",
    "se_delta1",
    "loglik_full",
    "loglik_no_abund",
    "loglik_no_prev",
)


@dataclass
class Step1Fit:
    """Step-1 fit of every taxon at given offsets, with the record of the estimator.

    Attributes
    ----------
    table : Table
        One row per taxon: ``taxon``, ``j`` (one-based taxon index), ``ok``,
        ``reason``, ``n_pos``, ``conv``, the estimates, ``a1_estimable``
        (whether the exposure coefficient of the abundance part is estimable;
        ``False`` for a taxon that is not fitted), the standard errors, P
        values and maximized log-likelihoods of the taxon fit, and the
        quantities of the detection regression (``p_prev_obs``,
        ``delta1_obs_hat``, ``se_delta1_obs``, ``prev_obs_conv``).
    fits : list of TaxonFit
        The taxon fits, in the order of the columns of the count matrix.
    offsets : ndarray, shape (n,)
        The sample-specific offsets, centered to mean zero.
    n, d : int
        Numbers of samples and taxa.
    iteration_diagnostics : Table
        One row per round of the alternating estimator: ``iteration``,
        ``two_way_iterations``, ``residual_rmse`` (root mean squared change of
        the offsets), ``max_offset_change``, ``n_informative_samples``,
        ``n_informative_taxa``, ``penalized_nll`` and ``n_fitted_taxa``.
    round_loglik : ndarray, shape (rounds, d)
        Maximized penalized log-likelihood of every taxon in every round
        (``NaN`` for a taxon that is not fitted).
    convergence : dict
        ``rule`` (``"fixed"`` or ``"convergence"``), ``iterations``,
        ``tolerance``, ``max_iterations``, ``last_change`` and ``converged``.
    shift_correction : dict or None
        Record of the common-shift correction.
    offset_source : str
        ``"amma"`` for estimated offsets and ``"supplied"`` for supplied ones.
    latent_presence_test : bool
        Whether the fit carries the likelihood-ratio test of the exposure
        coefficient of the presence part.
    boxcox_lambda : float
        The Box-Cox parameter of the abundance part (0 is the log scale).
    """

    table: Table
    fits: list[TaxonFit]
    offsets: FloatArray
    n: int
    d: int
    iteration_diagnostics: Table = field(default_factory=lambda: Table({}))
    round_loglik: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    convergence: dict[str, Any] = field(default_factory=dict)
    shift_correction: dict[str, Any] | None = None
    offset_source: str = "amma"
    latent_presence_test: bool = False
    boxcox_lambda: float = 0.0


def detection_regression(data: AmmaData) -> dict[str, np.ndarray]:
    """Logistic regression of the detection indicator of every taxon.

    Returns, per taxon, the P value of the likelihood-ratio test of the
    exposure coefficient, the coefficient, its standard error and the
    convergence indicator.  A taxon detected in every sample or in none has
    missing values.
    """
    d = data.d
    design = data.step1_design()
    p = np.full(d, np.nan)
    est = np.full(d, np.nan)
    se = np.full(d, np.nan)
    conv = np.zeros(d, dtype=bool)
    detected = (data.counts > 0).astype(np.float64)
    for j in range(d):
        r = detected[:, j]
        if np.all(r == r[0]):
            continue
        res = logistic_lrt(r, design, column=1)
        p[j], est[j], se[j], conv[j] = res.p, res.estimate, res.se, res.converged
    return {"p_prev_obs": p, "delta1_obs_hat": est, "se_delta1_obs": se, "prev_obs_conv": conv}


def fit_all_taxa(
    data: AmmaData,
    offsets: FloatArray,
    latent_presence_test: bool = False,
    boxcox_lambda: float = 0.0,
) -> Step1Fit:
    """Fit every taxon at the given offsets (centered to mean zero).

    With ``boxcox_lambda > 0`` the abundance part of every taxon is fitted on
    the Box-Cox scale (:func:`boxcox_scale`); the detection regression does
    not use the transformation.
    """
    offsets = np.asarray(offsets, dtype=np.float64)
    offsets = offsets - np.mean(offsets)
    design = data.step1_design()
    d = data.d
    scale = boxcox_scale(data.counts, offsets, boxcox_lambda) if boxcox_lambda > 0 else None
    fits = [
        fit_taxon(
            data.counts[:, j],
            design,
            offsets,
            latent_presence_test,
            None if scale is None else scale.taxon(j),
        )
        for j in range(d)
    ]
    columns: dict[str, Any] = {
        "taxon": np.array(data.taxon_names, dtype=object),
        "j": np.arange(1, d + 1),
        "ok": np.array([f.ok for f in fits], dtype=bool),
        "reason": np.array([f.reason for f in fits], dtype=object),
        "n_pos": np.array([f.n_pos for f in fits], dtype=int),
        "conv": np.array([f.conv for f in fits], dtype=bool),
    }
    for name in _TAXON_COLUMNS:
        columns[name] = np.array([getattr(f, name) for f in fits], dtype=np.float64)
        if name == "sigma":
            columns["a1_estimable"] = np.array([f.a1_estimable for f in fits], dtype=bool)
    columns.update(detection_regression(data))
    return Step1Fit(
        table=Table(columns),
        fits=fits,
        offsets=offsets,
        n=data.n,
        d=d,
        latent_presence_test=latent_presence_test,
        boxcox_lambda=float(boxcox_lambda),
    )


# ---------------------------------------------------------------------------
# Two-way decomposition of the residuals under the restriction
# ---------------------------------------------------------------------------


def weighted_projection(s: FloatArray, design: FloatArray, m: FloatArray) -> FloatArray:
    """Residual of the regression of ``s`` on ``design`` weighted by ``m``.

    Entries with weight zero are returned as zero.
    """
    keep = m > 0
    root = np.sqrt(m[keep])
    coefficient = qr_coef(qr_decompose(design[keep] * root[:, None]), s[keep] * root)
    coefficient[~np.isfinite(coefficient)] = 0.0
    out = s - design @ coefficient
    out[~keep] = 0.0
    return out


@dataclass
class TwoWayDecomposition:
    """Sample and taxon effects of the residual matrix.

    Attributes
    ----------
    sample_effects : ndarray, shape (n,)
        Sample effects ``s`` satisfying ``sum_i m_i f_i s_i = 0``.
    taxon_effects : ndarray, shape (d,)
        Taxon effects.
    iterations : int
        Number of sweeps.
    """

    sample_effects: FloatArray
    taxon_effects: FloatArray
    iterations: int


def two_way_decompose(resid: FloatArray, design: FloatArray) -> TwoWayDecomposition:
    """Least-squares decomposition of a residual matrix into sample and taxon effects.

    The filled cells of ``resid`` (the finite entries) are decomposed as
    ``r_ij = c_j + s_i`` by alternating taxon and sample means, with the sample
    effects replaced in every sweep by the residual of their regression on
    ``design`` weighted by the numbers ``m_i`` of filled cells.  The sweeps stop
    when no effect changes by ``1e-8`` or more, and after 100 sweeps at the
    latest.

    Parameters
    ----------
    resid : ndarray, shape (n, d)
        Residuals; cells without a residual are ``NaN``.
    design : ndarray, shape (n, q)
        Rows ``f_i`` of the restriction (intercept, exposure, covariates).

    Returns
    -------
    TwoWayDecomposition
    """
    resid = np.asarray(resid, dtype=np.float64)
    n, d = resid.shape
    filled = np.isfinite(resid)
    values = np.where(filled, resid, 0.0)
    m = filled.sum(axis=1).astype(np.float64)
    col_count = filled.sum(axis=0).astype(np.float64)
    s_hat = np.zeros(n)
    c_hat = np.zeros(d)
    it = 0
    for it in range(1, 101):
        old_s = s_hat
        old_c = c_hat
        with np.errstate(invalid="ignore", divide="ignore"):
            c_sum = np.sum(np.where(filled, values - s_hat[:, None], 0.0), axis=0)
            c_hat = np.where(col_count > 0, c_sum / col_count, 0.0)
            s_sum = np.sum(np.where(filled, values - c_hat[None, :], 0.0), axis=1)
            s_hat = np.where(m > 0, s_sum / m, 0.0)
        s_hat = weighted_projection(s_hat, design, m)
        delta = max(float(np.max(np.abs(s_hat - old_s))), float(np.max(np.abs(c_hat - old_c))))
        if math.isfinite(delta) and delta < 1e-8:
            break
    return TwoWayDecomposition(s_hat, c_hat, it)


def detected_residuals(data: AmmaData, step1: Step1Fit) -> FloatArray:
    """Residuals of the detected log counts from their conditional mean.

    For a fitted taxon and a sample in which it is detected, the residual is
    the log count minus the mean of the abundance distribution truncated to
    the detection region at the current offsets.  Other cells are ``NaN``.
    """
    design = data.step1_design()
    resid = np.full((data.n, data.d), np.nan)
    offsets = step1.offsets
    for j, ft in enumerate(step1.fits):
        if not ft.ok or ft.alpha is None:
            continue
        pos = data.counts[:, j] > 0
        if not np.any(pos):
            continue
        mu = design @ ft.alpha + offsets
        t = mu / ft.sigma
        denom = np.maximum(pnorm(t), 1e-12)
        exp_pos = mu + ft.sigma * dnorm(t) / denom
        resid[pos, j] = np.log(data.counts[pos, j]) - exp_pos[pos]
    return resid


# ---------------------------------------------------------------------------
# Common-shift correction
# ---------------------------------------------------------------------------


@dataclass
class _Mixture:
    k: int
    center: float
    w0: float
    pi: FloatArray
    mu: FloatArray
    tau2: FloatArray
    ll: float = float("nan")


def _mixture_loglik(b: FloatArray, v: FloatArray, par: _Mixture) -> float:
    with np.errstate(invalid="ignore", divide="ignore"):
        dens = par.pi[0] * dnorm(b, par.center, np.sqrt(v + par.w0**2))
        for k in range(par.k):
            dens = dens + par.pi[k + 1] * dnorm(b, par.mu[k], np.sqrt(v + par.w0**2 + par.tau2[k]))
        dens = np.where(dens <= 0, DBL_XMIN, dens)
        return float(np.sum(np.log(dens)))


def _mixture_em(
    b: FloatArray, v: FloatArray, par: _Mixture, bound: float, maxit: int = 500
) -> _Mixture | None:
    """EM iterations of the heteroscedastic mixture; ``None`` for a failed fit."""
    m = b.size
    k_comp = par.k
    par = _Mixture(par.k, par.center, par.w0, par.pi.copy(), par.mu.copy(), par.tau2.copy())
    ll = _mixture_loglik(b, v, par)
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(maxit):
            comp = np.zeros((m, k_comp + 1))
            comp[:, 0] = par.pi[0] * dnorm(b, par.center, np.sqrt(v + par.w0**2))
            for k in range(k_comp):
                comp[:, k + 1] = par.pi[k + 1] * dnorm(
                    b, par.mu[k], np.sqrt(v + par.w0**2 + par.tau2[k])
                )
            tot = np.sum(comp, axis=1)
            tot = np.where(tot <= 0, DBL_XMIN, tot)
            r = comp / tot[:, None]
            rbar = np.maximum(np.mean(r, axis=0), 1e-8)
            par.pi = rbar / np.sum(rbar)

            r0 = r[:, 0]
            u = r0 / (v + par.w0**2)
            par.center = float(np.maximum(-bound, np.minimum(bound, np.sum(u * b) / np.sum(u))))
            e2 = (b - par.center) ** 2
            for _inner in range(3):
                w = 1.0 / (v + par.w0**2)
                par.w0 = float(
                    np.sqrt(np.maximum(np.sum(r0 * w**2 * (e2 - v)) / np.sum(r0 * w**2), 1e-8))
                )
            for k in range(k_comp):
                rk = r[:, k + 1]
                w = 1.0 / (v + par.w0**2 + par.tau2[k])
                par.mu[k] = np.sum(rk * w * b) / np.sum(rk * w)
                ek = (b - par.mu[k]) ** 2
                for _inner in range(3):
                    w = 1.0 / (v + par.w0**2 + par.tau2[k])
                    par.tau2[k] = np.maximum(
                        np.sum(rk * w**2 * (ek - v - par.w0**2)) / np.sum(rk * w**2), 1e-8
                    )
            ll_new = _mixture_loglik(b, v, par)
            if not math.isfinite(ll_new):
                ll = ll_new
                break
            if math.isnan(ll):
                return None
            if abs(ll_new - ll) < 1e-8 * (1.0 + abs(ll_new)):
                ll = ll_new
                break
            ll = ll_new
    par.ll = ll
    return par


def shift_mixture_fit(b: FloatArray, v: FloatArray, bound: float) -> dict[str, Any]:
    """Two-group mixture of coefficients with known sampling variances.

    The model is

        b_j ~ pi_0 N(c, v_j + w0^2) + sum_{k=1}^K pi_k N(mu_k, v_j + w0^2 + tau_k^2),

    with ``K`` in {0, 1, 2} selected by ``-2 l + (2 + 3 K) log m`` and the null
    center ``c`` bounded to ``[-bound, bound]``.  Fewer than ten eligible
    coefficients give no fit (center 0).

    Returns
    -------
    dict
        ``center``, ``w0``, ``K``, ``pi0``, ``loglik``, ``n``, ``bound`` and
        ``clipped``.
    """
    b = np.asarray(b, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(b) & np.isfinite(v) & (v > 0)
    b = b[ok]
    v = v[ok]
    m = b.size
    none: dict[str, Any] = {
        "center": 0.0,
        "w0": float("nan"),
        "K": None,
        "pi0": float("nan"),
        "loglik": float("nan"),
        "n": m,
        "bound": bound,
        "clipped": False,
    }
    if m < 10 or not math.isfinite(bound) or bound < 0:
        return none
    ms = r_median(np.sqrt(v))
    c0 = max(-bound, min(bound, r_median(b)))
    w0_starts = (0.5 * ms, 1.0 * ms)
    fits: list[_Mixture] = []

    best0: _Mixture | None = None
    for w0 in w0_starts:
        par = _Mixture(0, c0, w0, np.array([1.0]), np.zeros(0), np.zeros(0))
        f = _mixture_em(b, v, par, bound)
        if f is None or not math.isfinite(f.ll):
            continue
        if best0 is None or f.ll > best0.ll:
            best0 = f
    if best0 is None:
        return none
    fits.append(best0)

    far = b[np.abs(b - c0) > 2 * ms]
    if far.size < 2:
        far = b
    tau2_0 = max(r_var(b) - r_median(v), r_median(v))
    for k_comp in (1, 2):
        probs = (np.arange(1, k_comp + 1) - 0.5) / k_comp
        mu_sets = [
            r_quantile(far, probs),
            r_quantile(b, probs),
            np.array([r_median(far)]) if k_comp == 1 else np.array([np.min(far), np.max(far)]),
        ]
        best: _Mixture | None = None
        for mu_start in mu_sets:
            for w0 in w0_starts:
                par = _Mixture(
                    k_comp,
                    c0,
                    w0,
                    np.concatenate([[0.5], np.full(k_comp, 0.5 / k_comp)]),
                    np.array(mu_start, dtype=np.float64),
                    np.full(k_comp, tau2_0),
                )
                f = _mixture_em(b, v, par, bound)
                if f is None or not math.isfinite(f.ll) or f.pi[0] < 0.05:
                    continue
                if best is None or f.ll > best.ll:
                    best = f
        if best is not None:
            fits.append(best)
    bic = [-2.0 * f.ll + (2 + 3 * f.k) * math.log(m) for f in fits]
    sel = fits[int(np.argmin(bic))]
    return {
        "center": sel.center,
        "w0": sel.w0,
        "K": sel.k,
        "pi0": float(sel.pi[0]),
        "loglik": sel.ll,
        "n": m,
        "bound": bound,
        "clipped": abs(sel.center) >= bound * (1 - 1e-8),
    }


def shift_correction(step1: Step1Fit, offsets: FloatArray, exposure: FloatArray) -> dict[str, Any]:
    """Estimate of the exposure component of the offsets.

    The estimate is minus the null center of the mixture of the abundance
    exposure coefficients with their standard errors, bounded by
    ``B = (3 / sqrt(2)) sd(offsets) / (sd_n(exposure) sqrt(n))``.  A taxon
    whose abundance exposure coefficient is not estimable has no standard
    error and does not contribute to the mixture.  The same
    mixture of the exposure coefficients of the detection regression is
    reported under ``prevalence``.
    """
    tab = step1.table
    n = offsets.size
    z = np.asarray(exposure, dtype=np.float64)
    sd_z = math.sqrt(float(np.mean((z - np.mean(z)) ** 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = float((3.0 / math.sqrt(2.0)) * r_sd(offsets) / (sd_z * math.sqrt(n)))
    if not math.isfinite(bound):
        bound = 0.0
    elig = tab["ok"].astype(bool)
    a1_hat = np.where(elig, np.asarray(tab["a1_hat"], dtype=np.float64), np.nan)
    abund = shift_mixture_fit(a1_hat, np.asarray(tab["se_a1"], dtype=np.float64) ** 2, bound)
    prev = shift_mixture_fit(
        np.asarray(tab["delta1_obs_hat"], dtype=np.float64),
        np.asarray(tab["se_delta1_obs"], dtype=np.float64) ** 2,
        bound,
    )
    return {
        "applied": True,
        "zeta_hat": -abund["center"],
        "bound": bound,
        "K": abund["K"],
        "pi0": abund["pi0"],
        "w0": abund["w0"],
        "n_eligible": abund["n"],
        "clipped": abund["clipped"],
        "loglik": abund["loglik"],
        "prevalence": {
            "zeta_hat": -prev["center"],
            "K": prev["K"],
            "pi0": prev["pi0"],
            "w0": prev["w0"],
            "n_eligible": prev["n"],
            "clipped": prev["clipped"],
            "loglik": prev["loglik"],
        },
    }


# ---------------------------------------------------------------------------
# The alternating estimator
# ---------------------------------------------------------------------------

_DIAGNOSTIC_COLUMNS = (
    "iteration",
    "two_way_iterations",
    "residual_rmse",
    "max_offset_change",
    "n_informative_samples",
    "n_informative_taxa",
    "penalized_nll",
    "n_fitted_taxa",
)


def _restriction_weights(data: AmmaData) -> FloatArray:
    detected = data.counts > 0
    n_detected = detected.sum(axis=0)
    fitted = (n_detected >= 5) & (n_detected < data.n)
    return detected[:, fitted].sum(axis=1).astype(np.float64)


def fit_step1(
    data: AmmaData,
    shift_correction_applied: bool = True,
    offsets: FloatArray | None = None,
    rounds: int | str = 2,
    tol: float = 1e-3,
    max_rounds: int = 50,
    latent_presence_test: bool = False,
    boxcox_lambda: float = 0.0,
) -> Step1Fit:
    """Estimate the sample-specific offsets and fit every taxon at them.

    Parameters
    ----------
    data : AmmaData
        The data; the response is not read.
    shift_correction_applied : bool
        Whether to remove the estimated exposure component of the offsets
        before the final fit (estimated offsets only).
    offsets : ndarray, optional
        Supplied offsets, one finite value per sample.  They are centered to
        mean zero and Step 1 is one fit of every taxon at them.
    rounds : int or "convergence"
        Number of rounds of the alternating estimator, or ``"convergence"`` to
        continue until the largest absolute change of an offset in one round
        is below ``tol``, with at most ``max_rounds`` rounds.
    tol : float
        Tolerance of the stopping rule under ``rounds="convergence"``.
    max_rounds : int
        Maximum number of rounds under ``rounds="convergence"``.
    latent_presence_test : bool
        Whether the taxon fits include the likelihood-ratio test of the
        exposure coefficient of the presence part.
    boxcox_lambda : float
        Box-Cox parameter of the abundance part.  The offsets are estimated on
        the log scale; with ``boxcox_lambda > 0`` the final fit at the offsets
        (or the fit at supplied offsets) is made on the Box-Cox scale.

    Returns
    -------
    Step1Fit

    Warns
    -----
    UserWarning
        Under ``rounds="convergence"`` when the tolerance is not reached.
    """
    n = data.n
    empty_diag = Table({name: np.zeros(0) for name in _DIAGNOSTIC_COLUMNS})
    if offsets is not None:
        offset = np.asarray(offsets, dtype=np.float64).reshape(-1)
        if offset.size != n or not np.all(np.isfinite(offset)):
            raise ValueError(f"The offsets must hold one finite value per sample ({n}).")
        offset = offset - np.mean(offset)
        supplied = fit_all_taxa(data, offset, latent_presence_test, boxcox_lambda)
        supplied.offsets = offset
        supplied.iteration_diagnostics = empty_diag
        supplied.round_loglik = np.zeros((0, data.d))
        supplied.shift_correction = (
            {
                "applied": False,
                "zeta_hat": float("nan"),
                "reason": "not applied with supplied offsets",
            }
            if shift_correction_applied
            else None
        )
        supplied.offset_source = "supplied"
        return supplied

    to_convergence = isinstance(rounds, str) and rounds == "convergence"
    if to_convergence:
        if not (isinstance(tol, (int, float)) and math.isfinite(tol) and tol > 0):
            raise ValueError("`step1_tol` must be one positive number.")
        n_iter = int(max_rounds)
    else:
        if isinstance(rounds, str):
            raise ValueError('`step1_rounds` must be a positive integer or "convergence".')
        n_iter = int(rounds)
    if n_iter < 1:
        raise ValueError("The number of rounds must be a positive integer.")

    design = data.step1_design()
    weights = _restriction_weights(data)
    offset = weighted_projection(np.zeros(n), design, weights)
    offset = offset - np.mean(offset)
    records: list[tuple[Any, ...]] = []
    round_loglik: list[FloatArray] = []
    fit: Step1Fit | None = None
    last_change = float("nan")
    n_done = 0

    for it in range(1, n_iter + 1):
        offset_previous = offset
        fit = fit_all_taxa(data, offset, latent_presence_test)
        resid_matrix = detected_residuals(data, fit)
        dec = two_way_decompose(resid_matrix, design)
        resid = dec.sample_effects.copy()
        resid[~np.isfinite(resid)] = 0.0
        resid = resid - np.mean(resid)
        offset = offset + resid
        offset = offset - np.mean(offset)
        filled = np.isfinite(resid_matrix)
        ok = fit.table["ok"].astype(bool)
        records.append(
            (
                it,
                dec.iterations,
                math.sqrt(float(np.mean(resid**2))),
                float(np.max(np.abs(resid))),
                int(np.sum(filled.sum(axis=1) > 0)),
                int(np.sum(filled.sum(axis=0) > 0)),
                -float(np.nansum(fit.table["loglik_full"][ok])),
                int(np.sum(ok)),
            )
        )
        round_loglik.append(np.asarray(fit.table["loglik_full"], dtype=np.float64).copy())
        n_done = it
        last_change = float(np.max(np.abs(offset - (offset_previous - np.mean(offset_previous)))))
        if to_convergence and last_change < tol:
            break
    converged: bool | None = (last_change < tol) if to_convergence else None
    if to_convergence and not converged:
        warnings.warn(
            f"Step 1: the largest change of an offset in the last of {n_done} "
            f"iterations is {last_change:.3g}, above the tolerance {tol:.3g}.  "
            "plot_convergence() draws the change of the offsets and the "
            "likelihood by iteration.",
            UserWarning,
            stacklevel=2,
        )
    assert fit is not None

    shift: dict[str, Any] | None = None
    if shift_correction_applied:
        shift = shift_correction(fit, offset, data.exposure)
        offset = offset - shift["zeta_hat"] * data.exposure
        offset = offset - np.mean(offset)

    final = fit_all_taxa(data, offset, latent_presence_test, boxcox_lambda)
    final.offsets = offset
    final.iteration_diagnostics = Table(
        {name: np.array([rec[i] for rec in records]) for i, name in enumerate(_DIAGNOSTIC_COLUMNS)}
    )
    final.round_loglik = np.vstack(round_loglik)
    final.convergence = {
        "rule": "convergence" if to_convergence else "fixed",
        "iterations": n_done,
        "tolerance": float(tol) if to_convergence else float("nan"),
        "max_iterations": n_iter if to_convergence else None,
        "last_change": last_change,
        "converged": converged,
    }
    final.shift_correction = shift
    final.offset_source = "amma"
    return final
