"""Step 2: reconstruction of the two parts and the de-sparsified lasso.

Each tested taxon contributes up to two columns built from the Step-1
conditional distribution of its mediator: the abundance column holds the
offset-corrected log count where the taxon is detected and the conditional
mean of the censored abundance where it is not; the prevalence column holds
one where the taxon is detected and the conditional probability that the zero
is a sampling zero where it is not.  A penalized response model is fitted on
the reconstructed design, and each tested coordinate is corrected by one
Newton step along a node-wise decorrelated direction.

This module corresponds to ``amma_step2.R`` of the R package AMMA.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._glmnet import GlmnetError, GlmnetFit, cv_glmnet, glmnet
from ._linalg import qr_solve
from ._rmath import DBL_EPSILON, dnorm, plogis, pnorm, r_sd, two_sided_normal_p
from ._table import Table
from .data import AmmaData
from .step1 import Step1Fit, TaxonFit, step1_scale
from .step2_exact_moment import exact_anchor, mediator_terms

FloatArray = NDArray[np.float64]
UniformSource = Callable[[int], Callable[[int], FloatArray]]

_STABILITY_COLUMNS = (
    "denominator0",
    "denominator",
    "denominator_ratio",
    "node_residual_r2",
    "score_variance",
    "imputation_variance",
    "score_variance_in_sample",
    "score_variance_crossfit",
    "crossfit_share",
    "node_input_coef",
    "node_nuisance_l1",
)


# ---------------------------------------------------------------------------
# The two-part conditional mediator distribution
# ---------------------------------------------------------------------------


@dataclass
class Posterior:
    """Parameters of the two-part conditional mediator distribution, by column.

    Attributes
    ----------
    rho : ndarray, shape (n, k)
        Probability that a zero is a sampling zero (zero where detected).
    mu_latent : ndarray, shape (n, k)
        Mean of the abundance part on the latent (offset-corrected) scale.
    kappa : ndarray, shape (n, k)
        Standardized truncation point.
    detected : ndarray of bool, shape (n, k)
        Detection indicator.
    sigma : ndarray, shape (k,)
        Scale of the abundance part of the taxon.
    available : ndarray of bool, shape (k,)
        Whether the Step-1 fit of the taxon gives a usable distribution.
    taxon : ndarray of int, shape (k,)
        One-based taxon index of the column.
    part : ndarray of str, shape (k,)
        ``"abundance"`` or ``"prevalence"``.
    """

    rho: FloatArray
    mu_latent: FloatArray
    kappa: FloatArray
    detected: NDArray[np.bool_]
    sigma: FloatArray
    available: NDArray[np.bool_]
    taxon: NDArray[np.intp]
    part: np.ndarray

    def usable(self) -> NDArray[np.bool_]:
        """Columns with an available distribution and a finite positive scale."""
        with np.errstate(invalid="ignore"):
            return np.asarray(self.available & np.isfinite(self.sigma) & (self.sigma > 0))

    def rows(self, rows: NDArray[np.intp] | NDArray[np.bool_]) -> Posterior:
        """The distribution restricted to a subset of the samples."""
        return Posterior(
            self.rho[rows],
            self.mu_latent[rows],
            self.kappa[rows],
            self.detected[rows],
            self.sigma,
            self.available,
            self.taxon,
            self.part,
        )

    def cols(self, cols: NDArray[np.intp]) -> Posterior:
        """The distribution restricted to a subset of the columns."""
        return Posterior(
            self.rho[:, cols],
            self.mu_latent[:, cols],
            self.kappa[:, cols],
            self.detected[:, cols],
            self.sigma[cols],
            self.available[cols],
            self.taxon[cols],
            self.part[cols],
        )

    def copy(self) -> Posterior:
        """A copy whose availability indicator can be modified."""
        return Posterior(
            self.rho,
            self.mu_latent,
            self.kappa,
            self.detected,
            self.sigma,
            self.available.copy(),
            self.taxon,
            self.part,
        )


@dataclass
class _ZeroPosterior:
    ok: bool
    p_sampling_given_zero: FloatArray
    truncated_mean: FloatArray
    imputation_var: FloatArray
    cross_var: FloatArray
    mu_latent: FloatArray
    kappa: FloatArray
    sigma: float


def _zero_posterior(
    counts: FloatArray,
    design: FloatArray,
    fit: TaxonFit | None,
    offsets: FloatArray,
    zeta: FloatArray | None = None,
) -> _ZeroPosterior:
    """Conditional distribution of the abundance at a zero count.

    ``zeta``, when given, is the detection limit of every sample on the
    Box-Cox scale: the mean is then ``D alpha`` without offset and the
    standardized truncation point is ``(zeta - D alpha) / sigma``.
    """
    n = counts.size
    nan = np.full(n, np.nan)
    empty = _ZeroPosterior(False, np.zeros(n), nan, np.zeros(n), np.zeros(n), nan, nan, math.nan)
    if fit is None or not fit.ok or fit.alpha is None or fit.delta is None:
        return empty
    sigma = float(fit.sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        return empty
    detected = counts > 0
    transformed = zeta is not None
    mu = design @ fit.alpha if transformed else design @ fit.alpha + offsets
    pi_struct = np.minimum(np.maximum(plogis(design @ fit.delta), 1e-10), 1 - 1e-10)
    alpha0 = (zeta - mu) / sigma if transformed else -mu / sigma
    cdf0 = pnorm(alpha0)
    pdf0 = dnorm(alpha0)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(cdf0 > 1e-12, pdf0 / cdf0, 0.0)
    p_sampling = pi_struct * cdf0 / ((1.0 - pi_struct) + pi_struct * cdf0 + 1e-300)
    pmean_latent = (mu - sigma * kappa) if transformed else (mu - sigma * kappa) - offsets
    v_trunc = sigma**2 * np.maximum(1.0 - alpha0 * kappa - kappa**2, 0.0)
    v_mix = p_sampling * v_trunc + p_sampling * (1.0 - p_sampling) * pmean_latent**2
    return _ZeroPosterior(
        ok=True,
        p_sampling_given_zero=np.where(detected, 0.0, p_sampling),
        truncated_mean=pmean_latent,
        imputation_var=np.where(detected, 0.0, np.maximum(v_mix, 0.0)),
        cross_var=np.where(detected, 0.0, p_sampling * (1.0 - p_sampling) * pmean_latent),
        mu_latent=mu if transformed else mu - offsets,
        kappa=alpha0,
        sigma=sigma,
    )


@dataclass
class Bundle:
    """Reconstructed design of a list of (taxon, part) pairs.

    Attributes
    ----------
    m : ndarray, shape (n, k)
        Reconstructed columns.
    omega : ndarray, shape (n, k)
        Conditional variances of the columns.
    cross_pairs : ndarray of int, shape (c, 2)
        Column indices (abundance, prevalence) of the taxa present in both parts.
    cross_values : ndarray, shape (n, c)
        Within-taxon conditional covariances of those pairs.
    d : ndarray, shape (n, pD)
        Exposure and covariates.
    y : ndarray, shape (n,)
        Response.
    taxa : ndarray of int
        One-based taxon index of every column.
    parts : ndarray of str
        Part of every column.
    posterior : Posterior
        Conditional mediator distribution of every column.
    """

    m: FloatArray
    omega: FloatArray
    cross_pairs: NDArray[np.intp]
    cross_values: FloatArray
    d: FloatArray
    y: FloatArray
    taxa: NDArray[np.intp]
    parts: np.ndarray
    posterior: Posterior


def build_bundle(
    data: AmmaData, step1: Step1Fit, taxa: NDArray[np.intp], parts: np.ndarray
) -> Bundle:
    """Reconstruct the columns of the given (taxon, part) pairs.

    Parameters
    ----------
    data : AmmaData
        The data.
    step1 : Step1Fit
        The Step-1 fit.
    taxa : ndarray of int
        One-based taxon indices.
    parts : ndarray of str
        ``"abundance"`` or ``"prevalence"`` for every pair.

    Returns
    -------
    Bundle
    """
    n = data.n
    k = int(taxa.size)
    design = data.step1_design()
    offsets = step1.offsets - np.mean(step1.offsets)
    scale = step1_scale(step1, data.counts)
    zeta = None if scale is None else scale.zeta
    m = np.zeros((n, k))
    omega = np.zeros((n, k))
    cross = np.zeros((n, k))
    rho = np.full((n, k), np.nan)
    mu_latent = np.full((n, k), np.nan)
    kappa = np.full((n, k), np.nan)
    detected = np.zeros((n, k), dtype=bool)
    sigma = np.full(k, np.nan)
    available = np.zeros(k, dtype=bool)
    for col in range(k):
        j = int(taxa[col]) - 1
        counts = data.counts[:, j]
        det = counts > 0
        detected[:, col] = det
        fit = step1.fits[j] if 0 <= j < len(step1.fits) else None
        post = _zero_posterior(counts, design, fit, offsets, zeta)
        if parts[col] == "abundance":
            value = np.zeros(n)
            if scale is None:
                value[det] = np.log(counts[det]) - offsets[det]
            else:
                value[det] = scale.w[det, j]
            if post.ok:
                value[~det] = post.p_sampling_given_zero[~det] * post.truncated_mean[~det]
                omega[:, col] = post.imputation_var
                cross[:, col] = post.cross_var
        else:
            value = det.astype(np.float64)
            if post.ok:
                phat = post.p_sampling_given_zero
                value = np.where(det, 1.0, phat)
                omega[:, col] = np.where(det, 0.0, np.maximum(phat * (1.0 - phat), 0.0))
        if post.ok:
            rho[:, col] = post.p_sampling_given_zero
            mu_latent[:, col] = post.mu_latent
            kappa[:, col] = post.kappa
            sigma[col] = post.sigma
            available[col] = True
        m[:, col] = value
    pairs = []
    for col in range(k):
        if parts[col] != "abundance":
            continue
        other = np.flatnonzero((taxa == taxa[col]) & (parts == "prevalence"))
        if other.size:
            pairs.append((col, int(other[0])))
    cross_pairs = np.array(pairs, dtype=np.intp).reshape(-1, 2)
    cross_values = cross[:, cross_pairs[:, 0]] if len(pairs) else np.zeros((n, 0))
    posterior = Posterior(
        rho, mu_latent, kappa, detected, sigma, available, taxa.astype(np.intp), parts
    )
    return Bundle(
        m,
        omega,
        cross_pairs,
        cross_values,
        data.step2_design(),
        data.response,
        taxa,
        parts,
        posterior,
    )


# ---------------------------------------------------------------------------
# Result of the de-sparsified lasso
# ---------------------------------------------------------------------------


@dataclass
class Step2Fit:
    """De-sparsified lasso fit on a reconstructed design.

    Attributes
    ----------
    p, estimate, se, statistic : ndarray, shape (pM,)
        Response-side P value, de-sparsified estimate (on the scale of the
        standardized column), standard error and Wald statistic of every
        mediator column.
    lasso_coef : ndarray
        Coefficient of the penalized anchor.
    stability : Table
        Diagnostics of every coordinate: ``stable``, ``failure_reason``,
        denominators, node-wise residual share, and score variances.
    degenerate : ndarray of bool
        Columns held fixed because they carry no variation relative to their
        conditional distribution.
    column_center, column_scale : ndarray
        Standardization applied to every column.
    lambda_selected : float
        Penalty of the anchor.
    initial_a0 : float
        Intercept of the anchor.
    initial_beta : ndarray
        Coefficients of the anchor (exposure and covariates, then mediators).
    cutpoints : ndarray or None
        Cutpoints of the ordinal anchor.
    active_set_size : int
        Number of nonzero mediator coefficients of the anchor.
    covariance : ndarray, shape (pM, pM)
        Covariance matrix of the de-sparsified estimates.
    converged : bool
        Whether every coordinate that is not degenerate is stable.
    count_dispersion : float
        Dispersion of the working variance of the count response.
    count_anchor_iterations : int or None
        Number of scoring steps of the exact-moment anchor.
    integrated_diagnostics : dict or None
        Record of the Monte Carlo integration of the binary and ordinal models.
    ordinal_variance_df, ordinal_variance_factor : float or None
        Degrees of freedom and factor of the ordinal score variance.
    analysis_keep : ndarray of bool
        Samples used in the fit.
    extra : dict
        Further intermediate quantities (engine-specific).
    """

    p: FloatArray
    estimate: FloatArray
    se: FloatArray
    statistic: FloatArray
    lasso_coef: FloatArray
    stability: Table
    degenerate: NDArray[np.bool_]
    column_center: FloatArray
    column_scale: FloatArray
    lambda_selected: float = math.nan
    initial_a0: float = math.nan
    initial_beta: FloatArray = field(default_factory=lambda: np.zeros(0))
    cutpoints: FloatArray | None = None
    active_set_size: int = 0
    covariance: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    converged: bool = False
    count_dispersion: float = math.nan
    count_anchor_iterations: int | None = None
    integrated_diagnostics: dict[str, Any] | None = None
    ordinal_variance_df: float | None = None
    ordinal_variance_factor: float | None = None
    analysis_keep: NDArray[np.bool_] = field(default_factory=lambda: np.zeros(0, dtype=bool))
    extra: dict[str, Any] = field(default_factory=dict)


class _Work:
    """Mutable per-coordinate results while the engines run."""

    def __init__(self, pm: int) -> None:
        self.p = np.full(pm, np.nan)
        self.estimate = np.full(pm, np.nan)
        self.se = np.full(pm, np.nan)
        self.statistic = np.full(pm, np.nan)
        self.lasso_coef = np.full(pm, np.nan)
        self.stable = np.zeros(pm, dtype=bool)
        self.failure_reason = np.array([None] * pm, dtype=object)
        self.cutpoint_projection = np.zeros(pm, dtype=bool)
        self.columns = {name: np.full(pm, np.nan) for name in _STABILITY_COLUMNS}

    def stability(self) -> Table:
        cols: dict[str, Any] = {"stable": self.stable, "failure_reason": self.failure_reason}
        cols.update(self.columns)
        cols["cutpoint_projection"] = self.cutpoint_projection
        return Table(cols)


def align_foldid(
    foldid: NDArray[np.intp] | None, keep: NDArray[np.bool_]
) -> NDArray[np.intp] | None:
    """Fold assignment of the samples an estimator keeps, renumbered from 1."""
    if foldid is None:
        return None
    foldid = np.asarray(foldid, dtype=np.intp)
    if foldid.size != keep.size:
        return None
    aligned = foldid[keep]
    values = np.unique(aligned)
    if aligned.size == 0 or values.size < 2:
        return None
    return np.searchsorted(values, aligned) + 1


def ordinal_variance_factor(
    n: int, n_cut: int, pd_: int, beta_med: FloatArray, rule: str = "df"
) -> tuple[float, int]:
    """Degrees-of-freedom factor of the ordinal empirical score variance.

    Returns ``n / max(n - df, 1)`` with ``df`` the number of cutpoints plus the
    number of unpenalized columns plus the number of nonzero mediator
    coefficients of the anchor (rule ``"df"``), or one (rule ``"empirical"``).
    """
    df = int(n_cut) + int(pd_) + int(np.sum(beta_med != 0))
    factor = n / max(n - df, 1) if rule == "df" else 1.0
    return float(factor), df


def ordinal_cutpoint_scores(y: NDArray[np.intp], gamma: FloatArray) -> FloatArray:
    """Scores of the cutpoints of the proportional-odds model.

    ``gamma[:, k]`` is ``P(Y <= k + 1)`` and ``y`` holds categories numbered
    from 1.
    """
    n = y.size
    k_cat = gamma.shape[1] + 1
    if gamma.shape[0] != n or k_cat < 3 or not np.all(np.isfinite(gamma)):
        return np.zeros((n, max(k_cat - 1, 0)))
    gamma_full = np.column_stack([np.zeros(n), gamma, np.ones(n)])
    a_full = gamma_full * (1.0 - gamma_full)
    pi_mat = np.maximum(gamma_full[:, 1:] - gamma_full[:, :-1], 1e-8)
    out = np.zeros((n, k_cat - 1))
    for k in range(1, k_cat):
        low = y == k
        high = y == k + 1
        out[low, k - 1] = a_full[low, k] / pi_mat[low, k - 1]
        out[high, k - 1] = -a_full[high, k] / pi_mat[high, k]
    return out


def count_dispersion(y: FloatArray, mu: FloatArray) -> float:
    """Moment estimate of the negative binomial dispersion at the mean ``mu``."""
    num = float(np.sum((y - mu) ** 2 - mu))
    den = float(np.sum(mu**2))
    if math.isfinite(num) and math.isfinite(den) and den > 0:
        return max(0.0, num / den)
    return 0.0


def _single_fit(
    x: FloatArray,
    y: FloatArray,
    lam: float,
    weights: FloatArray | None = None,
    penalty_factor: FloatArray | None = None,
    intercept: bool = True,
) -> GlmnetFit | None:
    try:
        return glmnet(
            x,
            y,
            lambda_=lam,
            weights=weights,
            penalty_factor=penalty_factor,
            standardize=True,
            intercept=intercept,
        )
    except GlmnetError:
        return None


# ---------------------------------------------------------------------------
# Cross-fitted outer product of the count response
# ---------------------------------------------------------------------------


def _crossfit_working(
    y: FloatArray,
    x: FloatArray,
    tr: NDArray[np.intp],
    te: NDArray[np.intp],
    lambda_sel: float,
    pen_fac: FloatArray,
    mean_fn: Callable[[float, FloatArray, NDArray[np.intp]], FloatArray],
    anchor_fn: Callable[[FloatArray, NDArray[np.intp]], FloatArray] | None,
) -> FloatArray | None:
    """Held-out difference ``y - mu`` of the count model fitted on the training rows."""
    try:
        fit = glmnet(x[tr], y[tr], family="poisson", lambda_=lambda_sel, penalty_factor=pen_fac)
    except GlmnetError:
        return None
    cf = np.concatenate([[fit.a0[0]], fit.beta[:, 0]])
    if np.all(cf == 0):
        # The fit at the single penalty value did not converge; it is repeated
        # along the decreasing penalty sequence extended to the selected value.
        try:
            path = glmnet(x[tr], y[tr], family="poisson", penalty_factor=pen_fac)
            lam = np.unique(np.concatenate([path.lambda_[path.lambda_ > lambda_sel], [lambda_sel]]))
            fit = glmnet(x[tr], y[tr], family="poisson", lambda_=lam, penalty_factor=pen_fac)
        except GlmnetError:
            return None
        a0_s, beta_s = fit.coef(lambda_sel)
        cf = np.concatenate([[a0_s[0]], beta_s[:, 0]])
        if np.all(cf == 0):
            return None
    if not np.all(np.isfinite(cf)):
        return None
    if anchor_fn is not None:
        cf = anchor_fn(cf, tr)
    mu = np.asarray(mean_fn(float(cf[0]), cf[1:], te), dtype=np.float64)
    mu = np.where(~np.isfinite(mu) | (mu < 1e-8), 1e-8, mu)
    return y[te] - mu


# ---------------------------------------------------------------------------
# The de-sparsified lasso
# ---------------------------------------------------------------------------


def debiased_lasso(
    bundle: Bundle,
    family: str,
    foldid: NDArray[np.intp],
    anchor_rule: str = "lambda.1se",
    variance_method: str = "in_sample",
    count_anchor: str = "exact",
    ordinal_variance: str = "df",
    integration_draws: int = 2000,
    integration_uniforms: UniformSource | None = None,
    degenerate_ratio: float = 0.01,
    tested: NDArray[np.bool_] | None = None,
) -> Step2Fit:
    """De-sparsified lasso on the reconstructed design.

    Parameters
    ----------
    bundle : Bundle
        Reconstructed design, response and conditional mediator distribution.
    family : {"gaussian", "binomial", "ordinal", "quasipoisson"}
        Response family.
    foldid : ndarray of int
        Fold assignment of the samples.
    anchor_rule : {"lambda.1se", "lambda.min"}
        Rule that selects the penalty of the anchor.
    variance_method : {"in_sample", "cf_full"}
        ``"cf_full"`` computes the outer product of the count score out of fold.
    count_anchor : {"exact", "plugin"}
        Anchor of the count response.
    ordinal_variance : {"df", "empirical"}
        Score variance of the ordinal response.
    integration_draws : int
        Number of Monte Carlo draws of the binary and ordinal response models.
    integration_uniforms : callable, optional
        Source of the uniform numbers of the Monte Carlo draws: a function of
        the chunk number that returns a function ``size -> uniforms``.
    degenerate_ratio : float
        A column whose standard deviation is below this fraction of the
        standard deviation of its conditional distribution is held fixed.
    tested : ndarray of bool, optional
        Columns whose coefficient is tested; the other columns are adjustment
        columns.  Implemented for the gaussian family only.

    Returns
    -------
    Step2Fit
    """
    if tested is not None and family != "gaussian":
        raise ValueError("Adjustment columns are implemented for the identity link only.")
    y_all = np.asarray(bundle.y, dtype=np.float64)
    m = np.array(bundle.m, dtype=np.float64, copy=True)
    d = np.asarray(bundle.d, dtype=np.float64)
    omega = np.array(bundle.omega, dtype=np.float64, copy=True)
    pm = m.shape[1]
    work = _Work(pm)
    degenerate = np.zeros(pm, dtype=bool)
    column_center = np.zeros(pm)
    column_scale = np.ones(pm)

    def result(**kwargs: Any) -> Step2Fit:
        return Step2Fit(
            p=work.p,
            estimate=work.estimate,
            se=work.se,
            statistic=work.statistic,
            lasso_coef=work.lasso_coef,
            stability=work.stability(),
            degenerate=degenerate,
            column_center=column_center,
            column_scale=column_scale,
            **kwargs,
        )

    if pm == 0:
        return result()
    keep = (
        np.isfinite(y_all)
        & np.all(np.isfinite(m), axis=1)
        & np.all(np.isfinite(d), axis=1)
        & np.all(np.isfinite(omega), axis=1)
    )
    y = y_all[keep]
    m = m[keep]
    d = d[keep]
    omega = omega[keep]
    posterior = bundle.posterior.rows(keep).copy()
    n = y.size
    pd_ = d.shape[1]
    if n <= pd_ + 5:
        return result(analysis_keep=keep)
    fold_id = align_foldid(foldid, keep)
    if fold_id is None:
        raise ValueError("`foldid` must assign every sample to one of at least two folds.")

    for k in range(pm):
        sd_k = r_sd(m[:, k])
        draw_sd = math.sqrt(max(sd_k**2, 0.0) + max(float(np.mean(omega[:, k])), 0.0))
        if (
            math.isfinite(sd_k)
            and math.isfinite(draw_sd)
            and draw_sd > 0
            and sd_k < degenerate_ratio * draw_sd
        ):
            degenerate[k] = True
            m[:, k] = 0.0
            omega[:, k] = 0.0
            posterior.available[k] = False
            work.failure_reason[k] = "degenerate_column"
            continue
        if not math.isfinite(sd_k) or sd_k <= 1e-10:
            continue
        column_center[k] = float(np.mean(m[:, k]))
        column_scale[k] = sd_k
        m[:, k] = (m[:, k] - column_center[k]) / sd_k
        omega[:, k] = omega[:, k] / sd_k**2
    cross_pairs = bundle.cross_pairs
    cross_values = np.array(bundle.cross_values, dtype=np.float64, copy=True)[keep]
    for q in range(cross_pairs.shape[0]):
        ka, kp = cross_pairs[q]
        if degenerate[ka] or degenerate[kp]:
            cross_values[:, q] = 0.0
        cross_values[:, q] = cross_values[:, q] / (column_scale[ka] * column_scale[kp])

    x = np.column_stack([d, m])
    p = x.shape[1]
    pen_fac = np.concatenate([np.zeros(pd_), np.ones(pm)])
    lambda_sel = math.nan
    cutpoints: FloatArray | None = None
    ord_gamma: FloatArray | None = None
    anchor_iterations: int | None = None
    all_rows = np.arange(n)

    if family in ("gaussian", "binomial", "quasipoisson"):
        glm_family = {"binomial": "binomial", "quasipoisson": "poisson"}.get(family, "gaussian")
        try:
            cvf = cv_glmnet(x, y, fold_id, family=glm_family, penalty_factor=pen_fac)
        except GlmnetError:
            return result(analysis_keep=keep)
        a0, beta = cvf.coef(anchor_rule)
        lambda_sel = cvf.lambda_1se if anchor_rule == "lambda.1se" else cvf.lambda_min
        if family == "quasipoisson" and count_anchor == "exact":
            b_exact, anchor_iterations = exact_anchor(
                np.concatenate([[a0], beta]),
                y,
                d,
                m,
                posterior,
                column_center,
                column_scale,
                lambda_sel,
                all_rows,
            )
            a0 = float(b_exact[0])
            beta = b_exact[1:].copy()
    elif family == "ordinal":
        from ._ordinalnet import ordinalnet

        levels = np.unique(y)
        y_idx = np.searchsorted(levels, y) + 1
        lam_seq = 10.0 ** np.linspace(-1.0, -3.0, 12)
        try:
            onf = ordinalnet(x, y_idx, levels.size, penalty_factors=pen_fac, lambda_vals=lam_seq)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            return result(analysis_keep=keep)
        finite = np.isfinite(onf.loglik)
        if not np.any(finite):
            return result(analysis_keep=keep)
        bic = np.where(finite, -2.0 * onf.loglik + math.log(n) * onf.n_nonzero, np.inf)
        sidx = int(np.argmin(bic))
        co = onf.coefs[sidx]
        n_int = levels.size - 1
        cutpoints = co[:n_int].copy()
        beta = -co[n_int:]
        a0 = 0.0
        eta_lp = x @ beta
        ord_gamma = plogis(cutpoints[None, :] - eta_lp[:, None])
    else:
        raise ValueError(f"unknown family {family!r}")

    beta_pen = beta[pd_:]

    def sigma2_imp_at(bp: FloatArray) -> FloatArray:
        v = omega @ (bp**2)
        for q in range(cross_pairs.shape[0]):
            ka, kp = cross_pairs[q]
            v = v + 2.0 * bp[ka] * bp[kp] * cross_values[:, q]
        return np.asarray(v, dtype=np.float64)

    sigma2_imp = sigma2_imp_at(beta_pen)
    lam_node = 0.50 * math.sqrt(math.log(max(p, 2)) / n)
    common: dict[str, Any] = {
        "lambda_selected": lambda_sel,
        "initial_a0": float(a0),
        "initial_beta": beta,
        "cutpoints": cutpoints,
        "active_set_size": int(np.sum(beta_pen != 0)),
        "analysis_keep": keep,
        "count_anchor_iterations": anchor_iterations,
    }
    extra: dict[str, Any] = {
        "x": x,
        "y": y,
        "pd": pd_,
        "lam_node": lam_node,
        "posterior": posterior,
        "family": family,
        "variance_method": variance_method,
        "uniforms": integration_uniforms,
        "draws": integration_draws,
    }

    if family in ("binomial", "ordinal") and bool(np.any(posterior.available)):
        from .step2_integrated import debiased_integrated_glm

        return debiased_integrated_glm(
            y=y,
            x=x,
            pd_=pd_,
            a0=float(a0),
            beta=beta,
            cutpoints=cutpoints,
            family=family,
            posterior=posterior,
            column_center=column_center,
            column_scale=column_scale,
            lam_node=lam_node,
            draws=integration_draws,
            uniforms=integration_uniforms,
            ordinal_variance=ordinal_variance,
            work=work,
            degenerate=degenerate,
            common=common,
            extra=extra,
        )

    decorrelated = np.full((n, pm), np.nan)
    score_effect = np.full((n, pm), np.nan)
    score_denominator = np.full(pm, np.nan)

    if family == "gaussian":
        eps = y - a0 - x @ beta
        df_active = int(np.sum(beta != 0)) + 1
        sigma2_hat = float(np.sum(eps**2)) / max(n - df_active, 1)
        sigma2_eps = max(sigma2_hat - float(np.mean(sigma2_imp)), 1e-8 * max(sigma2_hat, 1e-8))
        for mi in range(pm):
            if degenerate[mi] or (tested is not None and not tested[mi]):
                continue
            col = pd_ + mi
            xk = x[:, col]
            xrest = np.delete(x, col, axis=1)
            nf = _single_fit(xrest, xk, lam_node)
            if nf is None:
                continue
            zk = xk - (nf.a0[0] + xrest @ nf.beta[:, 0])
            denom = float(np.sum(zk * xk))
            if not math.isfinite(denom) or abs(denom) < 1e-8:
                continue
            z2 = float(np.sum(zk**2))
            decorrelated[:, mi] = zk
            score_effect[:, mi] = zk * eps
            score_denominator[mi] = denom
            work.columns["denominator0"][mi] = denom
            work.columns["denominator"][mi] = denom
            work.columns["denominator_ratio"][mi] = abs(denom) / max(abs(denom), DBL_EPSILON)
            imputation = float(np.sum(zk**2 * sigma2_imp))
            est = beta[col] + float(np.sum(zk * eps)) / denom
            se = math.sqrt((sigma2_eps * z2 + imputation) / denom**2)
            work.columns["score_variance"][mi] = sigma2_eps * z2
            work.columns["imputation_variance"][mi] = imputation
            work.stable[mi] = math.isfinite(se) and se > 0
            work.estimate[mi] = est
            work.se[mi] = se
            work.statistic[mi] = est / se if se > 0 else math.nan
            work.p[mi] = float(two_sided_normal_p(work.statistic[mi]))
            work.lasso_coef[mi] = beta_pen[mi]
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = (decorrelated * np.sqrt(np.maximum(sigma2_eps + sigma2_imp, 0.0))[:, None]).T @ (
                decorrelated * np.sqrt(np.maximum(sigma2_eps + sigma2_imp, 0.0))[:, None]
            )
            cov = cov / np.outer(score_denominator, score_denominator)
        extra.update(
            engine="gaussian",
            eps=eps,
            sigma2_eps=sigma2_eps,
            sigma2_hat=sigma2_hat,
            sigma2_imp=sigma2_imp,
            decorrelated=decorrelated,
            score_effect=score_effect,
            score_denominator=score_denominator,
        )
        return result(covariance=cov, converged=True, extra=extra, **common)

    # Generalized linear model on the reconstructed columns: the count response
    # at the exact observed-data moment, and the binary and ordinal responses
    # when no column carries a usable conditional distribution.
    score_x = x
    use_empirical = False
    ord_factor = 1.0
    ord_df: float | None = None
    cut_scores = np.zeros((n, 0))
    dispersion = math.nan
    mean_fn: Callable[[float, FloatArray, NDArray[np.intp]], FloatArray] | None = None
    anchor_fn: Callable[[FloatArray, NDArray[np.intp]], FloatArray] | None = None
    var_factor: FloatArray | None = None
    if family == "binomial":
        phat = plogis(a0 + x @ beta)
        wts = phat * (1.0 - phat)
        wts = np.where(~np.isfinite(wts) | (wts < 1e-6), 1e-6, wts)
        resid = y - phat
    elif family == "quasipoisson":
        terms = mediator_terms(beta_pen, m, posterior, column_center, column_scale)
        eta = a0 + d @ beta[:pd_] + np.sum(terms.log_moment, axis=1)
        eta = np.minimum(np.maximum(eta, -20.0), 20.0)
        mu = np.exp(eta)
        mu = np.where(~np.isfinite(mu) | (mu < 1e-8), 1e-8, mu)
        score_x = x.copy()
        score_x[:, pd_:] = terms.h_std
        dispersion = count_dispersion(y, mu)
        variance_factor = np.maximum(1.0 + dispersion * mu, 1.0)
        resid = (y - mu) / variance_factor
        wts = mu / variance_factor
        wts = np.where(~np.isfinite(wts) | (wts < 1e-8), 1e-8, wts)
        use_empirical = True
        var_factor = variance_factor

        def mean_fn(a0_f: float, b_f: FloatArray, rows: NDArray[np.intp]) -> FloatArray:
            terms_f = mediator_terms(
                b_f[pd_:], m[rows], posterior.rows(rows), column_center, column_scale
            )
            eta_f = a0_f + d[rows] @ b_f[:pd_] + np.sum(terms_f.log_moment, axis=1)
            return np.asarray(np.exp(np.minimum(np.maximum(eta_f, -20.0), 20.0)))

        if count_anchor == "exact":

            def anchor_fn(b_f: FloatArray, rows: NDArray[np.intp]) -> FloatArray:
                return exact_anchor(
                    b_f, y, d, m, posterior, column_center, column_scale, lambda_sel, rows
                )[0]

        extra.update(score_x=score_x, mu=mu, pairing=terms.pairing)
    else:
        assert ord_gamma is not None and cutpoints is not None
        ord_factor, ord_df = ordinal_variance_factor(
            n, cutpoints.size, pd_, beta_pen, ordinal_variance
        )
        gam_full = np.column_stack([np.zeros(n), ord_gamma, np.ones(n)])
        pi_mat = np.maximum(gam_full[:, 1:] - gam_full[:, :-1], 1e-8)
        a_full = gam_full * (1.0 - gam_full)
        dpi = a_full[:, :-1] - a_full[:, 1:]
        levels = np.unique(y)
        yint = np.searchsorted(levels, y)
        resid = dpi[np.arange(n), yint] / pi_mat[np.arange(n), yint]
        wts = np.sum(dpi**2 / pi_mat, axis=1)
        wts = np.where(~np.isfinite(wts) | (wts < 1e-6), 1e-6, wts)
        resid = np.where(np.isfinite(resid), resid, 0.0)
        cut_scores = ordinal_cutpoint_scores(yint + 1, ord_gamma)

    var_score_cf = np.full(pm, np.nan)
    fold_working: list[dict[str, Any]] = []
    if variance_method == "cf_full" and use_empirical and mean_fn is not None:
        assert var_factor is not None
        folds = np.unique(fold_id)
        contrib = np.full((n, pm), np.nan)
        for f in folds:
            tr = np.flatnonzero(fold_id != f)
            te = np.flatnonzero(fold_id == f)
            if tr.size < 10 or te.size == 0:
                continue
            r_te = resid[te]
            diff = _crossfit_working(y, x, tr, te, lambda_sel, pen_fac, mean_fn, anchor_fn)
            if diff is not None:
                r_te = diff / var_factor[te]
            w_tr = wts[tr]
            if not np.all(np.isfinite(w_tr)) or float(np.sum(w_tr)) <= 0:
                continue
            fold_working.append({"tr": tr, "te": te, "r_te": r_te, "w_tr": w_tr})
            for mi in range(pm):
                col = pd_ + mi
                rest_tr = np.delete(score_x[tr], col, axis=1)
                nf = _single_fit(rest_tr, score_x[tr, col], lam_node, weights=w_tr)
                if nf is None:
                    continue
                g_te = nf.a0[0] + np.delete(score_x[te], col, axis=1) @ nf.beta[:, 0]
                contrib[te, mi] = (score_x[te, col] - g_te) * r_te
        nobs = np.sum(~np.isnan(contrib), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            centred = contrib - np.nanmean(contrib, axis=0)[None, :]
            v = np.nansum(centred**2, axis=0) * (n / np.maximum(nobs, 1))
        v = np.where(nobs < 0.5 * n, np.nan, v)
        var_score_cf = v
        work.columns["crossfit_share"] = nobs / n
        work.columns["score_variance_crossfit"] = var_score_cf.copy()

    for mi in range(pm):
        if degenerate[mi]:
            continue
        col = pd_ + mi
        xk = score_x[:, col]
        xrest = np.delete(score_x, col, axis=1)
        nf = _single_fit(xrest, xk, lam_node, weights=wts, penalty_factor=np.ones(p - 1))
        if nf is None:
            work.failure_reason[mi] = "nodewise_fit_failed"
            continue
        node_coef = nf.beta[:, 0]
        if node_coef.size >= pd_:
            work.columns["node_input_coef"][mi] = node_coef[0]
            work.columns["node_nuisance_l1"][mi] = float(np.sum(np.abs(node_coef[:pd_])))
        zk = xk - (nf.a0[0] + xrest @ node_coef)
        weighted_mean = float(np.sum(wts * xk) / np.sum(wts))
        weighted_variance = float(np.sum(wts * (xk - weighted_mean) ** 2))
        node_information = float(np.sum(wts * zk**2))
        share = node_information / max(weighted_variance, DBL_EPSILON)
        score = zk * resid
        score_eff = score
        denom0 = float(np.sum(wts * zk * xk))
        if family == "ordinal" and cut_scores.shape[1] > 0:
            cut_info = cut_scores.T @ cut_scores / n
            cut_cov = cut_scores.T @ score / n
            cut_coef = qr_solve(cut_info, cut_cov)
            if cut_coef is None or not np.all(np.isfinite(cut_coef)):
                work.failure_reason[mi] = "cutpoint_projection_failed"
                continue
            score_eff = score - cut_scores @ cut_coef
            denom0 = denom0 - float(cut_cov @ cut_coef) * n
            work.cutpoint_projection[mi] = True
        denom = denom0
        work.columns["denominator0"][mi] = denom0
        work.columns["denominator"][mi] = denom
        ratio = abs(denom) / max(abs(denom0), DBL_EPSILON)
        work.columns["denominator_ratio"][mi] = ratio
        work.columns["node_residual_r2"][mi] = 1.0 - share
        decorrelated[:, mi] = zk
        score_effect[:, mi] = score_eff
        score_denominator[mi] = denom
        if not math.isfinite(denom) or abs(denom) < 1e-8:
            work.failure_reason[mi] = "near_zero_denominator"
            continue
        if family == "ordinal" or use_empirical:
            var_score = float(np.sum((score_eff - np.mean(score_eff)) ** 2))
        else:
            var_score = float(np.sum(zk**2 * wts))
        work.columns["score_variance_in_sample"][mi] = var_score
        if math.isfinite(var_score_cf[mi]) and var_score_cf[mi] > 0:
            var_score = float(var_score_cf[mi])
        if family == "ordinal":
            var_score = var_score * ord_factor
        imputation = 0.0
        if not (use_empirical or family == "ordinal"):
            imputation = float(np.sum(zk**2 * wts**2 * sigma2_imp))
        work.columns["score_variance"][mi] = var_score
        work.columns["imputation_variance"][mi] = imputation
        est = beta[col] + float(np.sum(score_eff)) / denom
        with np.errstate(invalid="ignore"):
            se = float(np.sqrt(var_score + imputation)) / abs(denom)
        work.estimate[mi] = est
        work.se[mi] = se
        with np.errstate(invalid="ignore", divide="ignore"):
            work.statistic[mi] = np.float64(est) / np.float64(se)
        work.p[mi] = float(two_sided_normal_p(work.statistic[mi]))
        work.lasso_coef[mi] = beta_pen[mi]
        stable = (
            math.isfinite(work.p[mi])
            and math.isfinite(se)
            and se > 0
            and math.isfinite(share)
            and share >= 1e-4
            and math.isfinite(ratio)
            and ratio >= 0.05
            and math.isfinite(var_score)
            and var_score > 0
        )
        work.stable[mi] = stable
        if not stable:
            work.failure_reason[mi] = "near_singular_score"

    with np.errstate(invalid="ignore", divide="ignore"):
        if family == "ordinal" or use_empirical:
            numerator = score_effect.T @ score_effect
        else:
            scaled = decorrelated * np.sqrt(np.maximum(wts + wts**2 * sigma2_imp, 0.0))[:, None]
            numerator = scaled.T @ scaled
        cov = numerator * ord_factor / np.outer(score_denominator, score_denominator)
    extra.update(
        engine="glm",
        score_x=score_x,
        wts=wts,
        resid=resid,
        cutpoint_scores=cut_scores,
        ordinal_factor=ord_factor,
        use_empirical=use_empirical,
        fold_working=fold_working,
        sigma2_imp=sigma2_imp,
        decorrelated=decorrelated,
        score_effect=score_effect,
        score_denominator=score_denominator,
    )
    return result(
        covariance=cov,
        converged=bool(np.all(work.stable | degenerate)),
        count_dispersion=dispersion,
        ordinal_variance_df=ord_df,
        ordinal_variance_factor=ord_factor if family == "ordinal" else None,
        extra=extra,
        **common,
    )
