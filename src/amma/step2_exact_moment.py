"""Exact observed-data moment of the log link over the two-part mediator distribution.

At an observed zero the conditional distribution of the two parts ``(V^a,
V^p)`` of a taxon is a mixture: with probability ``1 - rho`` the taxon is
absent and both parts are zero; with probability ``rho`` it is present and
undetected, ``V^p = 1`` and ``V^a`` follows the fitted normal distribution
truncated to the region below the detection threshold.  With ``kappa`` the
standardized truncation point and ``mu`` the mean on the latent scale,

    A_ij = exp{t_p + t_a mu_ij + t_a^2 sigma_j^2 / 2}
           Phi(kappa_ij - t_a sigma_j) / Phi(kappa_ij),
    M_ij = 1 - rho_ij + rho_ij A_ij,

and at a detected cell ``M_ij = exp{t_a V^a_ij + t_p}``.  The conditional mean
of a count response is ``exp(eta^x)`` times the product of ``M_ij`` over the
taxa in the model.

This module corresponds to ``amma_step2_exact_moment.R`` of the R
package AMMA.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._glm import GlmError, glm_fit
from ._glmnet import GlmnetError, glmnet
from ._rmath import dnorm_log, pnorm_log

if TYPE_CHECKING:
    from .step2 import Posterior

FloatArray = NDArray[np.float64]


def log_add(a: FloatArray, b: FloatArray) -> FloatArray:
    """``log(exp(a) + exp(b))`` with ``-inf`` absorbed."""
    m = np.maximum(a, b)
    finite = np.isfinite(m)
    out = np.full(m.shape, -np.inf)
    out[finite] = m[finite] + np.log(np.exp(a[finite] - m[finite]) + np.exp(b[finite] - m[finite]))
    return out


def inverse_mills(x: FloatArray) -> FloatArray:
    """Inverse Mills ratio ``phi(x) / Phi(x)``, evaluated on the log scale."""
    return np.exp(dnorm_log(x) - pnorm_log(x))


def two_part_moment(
    t_a: float,
    t_p: float,
    value: FloatArray,
    rho: FloatArray,
    mu_latent: FloatArray,
    kappa: FloatArray,
    sigma: float,
    detected: NDArray[np.bool_],
    log_clamp: float = 30.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Log moment of one taxon and its derivatives with respect to ``t_a`` and ``t_p``.

    Parameters
    ----------
    t_a, t_p : float
        Coefficients of the abundance and prevalence parts on the raw scale.
    value : ndarray
        Abundance part, read only where the taxon is detected.
    rho : ndarray
        Probability that an observed zero is a sampling zero.
    mu_latent, kappa : ndarray
        Latent-scale mean and standardized truncation point.
    sigma : float
        Scale of the abundance part.
    detected : ndarray of bool
        Detection indicator.
    log_clamp : float
        Bound of the logarithm of ``A_ij``.

    Returns
    -------
    log_m, d_a, d_p : ndarray
    """
    n = detected.size
    log_m = np.zeros(n)
    d_a = np.zeros(n)
    d_p = np.zeros(n)
    log_m[detected] = t_a * value[detected] + t_p
    d_a[detected] = value[detected]
    d_p[detected] = 1.0

    with np.errstate(invalid="ignore"):
        zero = np.flatnonzero(~detected & np.isfinite(rho) & (rho > 0))
    if zero.size == 0:
        return log_m, d_a, d_p
    r = np.minimum(rho[zero], 1.0)
    mu = mu_latent[zero]
    kp = kappa[zero]
    shifted = kp - t_a * sigma
    log_a = t_p + t_a * mu + 0.5 * t_a**2 * sigma**2 + pnorm_log(shifted) - pnorm_log(kp)
    log_a = np.minimum(np.maximum(log_a, -log_clamp), log_clamp)
    with np.errstate(divide="ignore"):
        log_absent = np.where(r >= 1, -np.inf, np.log1p(-r))
        log_present = np.log(r) + log_a
    log_m[zero] = log_add(log_absent, log_present)
    w = np.exp(log_present - log_m[zero])
    w[~np.isfinite(w)] = 0.0
    d_p[zero] = w
    d_a[zero] = w * (mu + t_a * sigma**2 - sigma * inverse_mills(shifted))
    return log_m, d_a, d_p


@dataclass
class MediatorTerms:
    """Mediator contribution to the log mean and the score directions.

    Attributes
    ----------
    log_moment : ndarray, shape (n, pM)
        Contribution of every column to the log mean; a taxon held in both
        parts contributes through its abundance column.
    h_std : ndarray, shape (n, pM)
        Score direction of every column on the standardized scale.
    pairing : list of str
        Treatment of every column: ``"abundance_only"``, ``"prevalence_only"``,
        ``"joint_abundance"``, ``"joint_prevalence"`` or ``"plugin"``.
    """

    log_moment: FloatArray
    h_std: FloatArray
    pairing: list[str]


def mediator_terms(
    beta_pen: FloatArray,
    m_std: FloatArray,
    posterior: Posterior | None,
    center: FloatArray,
    scale: FloatArray,
) -> MediatorTerms:
    """Exact-moment terms of every column of a standardized mediator design.

    A column standardized as ``(V - c_k) / s_k`` with coefficient ``beta_k``
    has raw-scale coefficient ``t_k = beta_k / s_k``; it contributes
    ``log M_k(t_k) - beta_k c_k / s_k`` to the log mean and ``(H_k - c_k) /
    s_k`` to the score, with ``H_k`` the raw-scale derivative.  A column
    without a usable conditional distribution keeps the linear term.  A taxon
    with one column in each part is integrated once, jointly.
    """
    n, pm = m_std.shape
    log_moment = np.zeros((n, pm))
    h_std = np.zeros((n, pm))
    pairing = ["plugin"] * pm
    sk = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    ck = np.where(np.isfinite(center), center, 0.0)

    usable = np.zeros(pm, dtype=bool)
    if posterior is not None:
        usable = posterior.usable()
    labelled = posterior is not None
    is_prev = np.zeros(pm, dtype=bool)
    partner = np.full(pm, -1, dtype=int)
    if labelled and posterior is not None:
        is_prev = posterior.part == "prevalence"
        seen: list[int] = []
        for tj in posterior.taxon[usable]:
            if int(tj) in seen:
                continue
            seen.append(int(tj))
            same = usable & (posterior.taxon == tj)
            abundance_cols = np.flatnonzero(same & ~is_prev)
            prevalence_cols = np.flatnonzero(same & is_prev)
            if abundance_cols.size == 1 and prevalence_cols.size == 1:
                partner[abundance_cols[0]] = prevalence_cols[0]
                partner[prevalence_cols[0]] = abundance_cols[0]

    done = np.zeros(pm, dtype=bool)
    for k in range(pm):
        if done[k]:
            continue
        value = m_std[:, k] * sk[k] + ck[k]
        t_k = beta_pen[k] / sk[k]
        if not usable[k] or posterior is None:
            log_moment[:, k] = t_k * value - beta_pen[k] * ck[k] / sk[k]
            h_std[:, k] = (value - ck[k]) / sk[k]
            done[k] = True
            continue
        if partner[k] >= 0:
            ka = partner[k] if is_prev[k] else k
            kp = k if is_prev[k] else partner[k]
            log_m, d_a, d_p = two_part_moment(
                beta_pen[ka] / sk[ka],
                beta_pen[kp] / sk[kp],
                m_std[:, ka] * sk[ka] + ck[ka],
                posterior.rho[:, ka],
                posterior.mu_latent[:, ka],
                posterior.kappa[:, ka],
                float(posterior.sigma[ka]),
                posterior.detected[:, ka],
            )
            log_moment[:, ka] = (
                log_m - beta_pen[ka] * ck[ka] / sk[ka] - beta_pen[kp] * ck[kp] / sk[kp]
            )
            log_moment[:, kp] = 0.0
            h_std[:, ka] = (d_a - ck[ka]) / sk[ka]
            h_std[:, kp] = (d_p - ck[kp]) / sk[kp]
            pairing[ka] = "joint_abundance"
            pairing[kp] = "joint_prevalence"
            done[ka] = done[kp] = True
            continue
        if is_prev[k]:
            log_m, _, d_p = two_part_moment(
                0.0,
                t_k,
                value,
                posterior.rho[:, k],
                posterior.mu_latent[:, k],
                posterior.kappa[:, k],
                float(posterior.sigma[k]),
                posterior.detected[:, k],
            )
            log_moment[:, k] = log_m - beta_pen[k] * ck[k] / sk[k]
            h_std[:, k] = (d_p - ck[k]) / sk[k]
            pairing[k] = "prevalence_only"
            done[k] = True
            continue
        log_m, d_a, _ = two_part_moment(
            t_k,
            0.0,
            value,
            posterior.rho[:, k],
            posterior.mu_latent[:, k],
            posterior.kappa[:, k],
            float(posterior.sigma[k]),
            posterior.detected[:, k],
        )
        log_moment[:, k] = log_m - beta_pen[k] * ck[k] / sk[k]
        h_std[:, k] = (d_a - ck[k]) / sk[k]
        pairing[k] = "abundance_only"
        done[k] = True
    return MediatorTerms(log_moment, h_std, pairing)


@dataclass
class ExactMean:
    """Exact-moment mean of a count response on a subset of the samples."""

    mu: FloatArray
    eta: FloatArray
    h: FloatArray
    offset: FloatArray


def exact_mean(
    b: FloatArray,
    d: FloatArray,
    m: FloatArray,
    posterior: Posterior | None,
    center: FloatArray,
    scale: FloatArray,
    rows: NDArray[np.intp],
) -> ExactMean:
    """Mean ``exp(a0 + D'b_D) prod_j M_ij(b)`` with its score directions.

    ``b`` is ``(a0, b_D, b_M)`` with ``b_M`` on the standardized scale of the
    mediator columns ``m``.
    """
    pd_ = d.shape[1]
    pm = m.shape[1]
    post_rows = None if posterior is None else posterior.rows(rows)
    tm = mediator_terms(b[1 + pd_ : 1 + pd_ + pm], m[rows], post_rows, center, scale)
    offset = np.sum(tm.log_moment, axis=1)
    eta = b[0] + d[rows] @ b[1 : 1 + pd_] + offset
    eta = np.minimum(np.maximum(eta, -20.0), 20.0)
    mu = np.exp(eta)
    mu = np.where(~np.isfinite(mu) | (mu < 1e-8), 1e-8, mu)
    return ExactMean(mu, eta, tm.h_std, offset)


def refit_nuisance(
    b: FloatArray,
    y: FloatArray,
    d: FloatArray,
    m: FloatArray,
    posterior: Posterior | None,
    center: FloatArray,
    scale: FloatArray,
    rows: NDArray[np.intp],
    objective: Callable[[FloatArray], float] | None = None,
) -> FloatArray:
    """Re-solve the unpenalized block under the exact moment.

    The intercept, exposure and covariate coefficients are refitted by the
    Poisson score equations with the mediator block held at its value in
    ``b``.  The refit is kept only when the iteration converged and, when
    ``objective`` is supplied, when the objective does not increase.
    """
    pd_ = d.shape[1]
    failed = bool(np.all(b == 0))
    mm = exact_mean(b, d, m, posterior, center, scale, rows)
    design = np.column_stack([np.ones(rows.size), d[rows]])
    try:
        g = glm_fit(
            design,
            y[rows],
            "poisson",
            offset=mm.offset,
            start=None if failed else b[: pd_ + 1],
        )
    except GlmError:
        return b
    if not g.converged or not np.all(np.isfinite(g.coefficients)):
        return b
    b_try = b.copy()
    b_try[: pd_ + 1] = g.coefficients
    if objective is not None:
        f_start = math.inf if failed else objective(b)
        f_try = objective(b_try)
        if not math.isfinite(f_try) or f_try > f_start:
            return b
    return b_try


def exact_anchor(
    b: FloatArray,
    y: FloatArray,
    d: FloatArray,
    m: FloatArray,
    posterior: Posterior | None,
    center: FloatArray,
    scale: FloatArray,
    lam: float,
    rows: NDArray[np.intp],
    maxit: int = 30,
    tol: float = 1e-7,
) -> tuple[FloatArray, int]:
    """Penalized quasi-likelihood estimate of the exact-moment model.

    Minimizes ``-(1/n) sum_i {y_i eta_i(b) - mu_i(b)} + lam sum_k |b_Mk|`` by
    penalized Fisher scoring from ``b`` (after :func:`refit_nuisance`): each
    step is the weighted lasso of the working response on the score directions
    with weights ``mu``, and the step is halved until the objective does not
    increase.

    Returns
    -------
    b : ndarray
        The estimate ``(a0, b_D, b_M)``.
    iterations : int
        Number of scoring steps.
    """
    pd_ = d.shape[1]
    pm = m.shape[1]
    b = np.asarray(b, dtype=np.float64).copy()
    usable = np.zeros(pm, dtype=bool) if posterior is None else posterior.usable()
    if not np.any(usable) or not math.isfinite(lam):
        return b, 0
    yy = y[rows]
    n = rows.size

    def objective(bb: FloatArray) -> float:
        mm = exact_mean(bb, d, m, posterior, center, scale, rows)
        return float(-np.mean(yy * mm.eta - mm.mu) + lam * np.sum(np.abs(bb[1 + pd_ :])))

    b = refit_nuisance(b, y, d, m, posterior, center, scale, rows, objective)
    f0 = objective(b)
    pen = np.concatenate([np.zeros(pd_), np.ones(pm)])
    it = 0
    for it in range(1, maxit + 1):
        mm = exact_mean(b, d, m, posterior, center, scale, rows)
        xw = np.column_stack([d[rows], mm.h])
        work = (yy - mm.mu) / mm.mu + xw @ b[1:] + b[0]
        try:
            fit = glmnet(
                xw,
                work,
                family="gaussian",
                weights=mm.mu,
                lambda_=lam * n / float(np.sum(mm.mu)),
                penalty_factor=pen,
                standardize=False,
                intercept=True,
            )
        except GlmnetError:
            break
        b_new = np.concatenate([[fit.a0[0]], fit.beta[:, 0]])
        if not np.all(np.isfinite(b_new)):
            break
        step = 1.0
        accepted = False
        f_try = f0
        b_try = b
        for _ in range(12):
            b_try = b + step * (b_new - b)
            f_try = objective(b_try)
            if math.isfinite(f_try) and f_try <= f0 + 1e-12:
                accepted = True
                break
            step /= 2.0
        if not accepted:
            break
        done = abs(f0 - f_try) < tol * (abs(f0) + tol)
        b = b_try
        f0 = f_try
        if done:
            break
    return b, it
