"""De-sparsified inference for binary and ordinal responses by integration.

A logit or cumulative-logit response probability is not affine in the
mediator, so its value at the conditional mean of the mediator is not the
response probability given the observed data.  The response probability, the
score and the information are therefore averaged over draws from the two-part
conditional mediator distribution, and the same draws are used in every
quantity.

For the binary response the integrated score is ``Q_i (Y_i - pbar_i)`` with
``Q_i = pdot_i / {pbar_i (1 - pbar_i)}`` and the information is ``sum_i w_i
Q_i Q_i'`` with ``w_i = pbar_i (1 - pbar_i)``, so the node-wise regressions are
weighted regressions on ``Q``.  For the ordinal response the score and the
information are written through a stacked design with one row per (sample,
category), in which the cutpoints are unpenalized columns.

This module corresponds to ``amma_step2_integrated_glm.R`` of the R
package AMMA.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ._glmnet import GlmnetError, glmnet
from ._rmath import DBL_EPSILON, DBL_XMIN, plogis, pnorm_log, qnorm_from_log, two_sided_normal_p

if TYPE_CHECKING:
    from .step2 import Posterior, Step2Fit, _Work

FloatArray = NDArray[np.float64]
UniformSource = Callable[[int], Callable[[int], FloatArray]]

_CHUNK = 250


def truncated_normal(u: FloatArray, kappa: FloatArray) -> FloatArray:
    """Standard normal draws truncated to ``(-inf, kappa]`` by inversion.

    ``Phi^{-1}{u Phi(kappa)}`` is evaluated on the log scale, so that a cell
    whose truncation point is far below zero still gives a finite draw.
    """
    u = np.minimum(np.maximum(u, 1e-300), 1.0 - 1e-16)
    z = qnorm_from_log(np.log(u) + pnorm_log(kappa))
    z = np.where(np.isfinite(z), z, kappa)
    return np.minimum(z, kappa)


@dataclass
class _Block:
    idx: NDArray[np.intp]
    rho: FloatArray
    mu_latent: FloatArray
    kappa: FloatArray
    sigma: float
    cols: NDArray[np.intp]
    is_prev: NDArray[np.bool_]
    center: FloatArray
    scale: FloatArray


class DrawDesign:
    """Draws of the standardized mediator design.

    A cell varies across draws when its column has a usable conditional
    distribution, the taxon is not detected in the sample, and the probability
    of a sampling zero is positive; every other cell keeps its value.  A taxon
    held in both parts is drawn once: one indicator of presence and one
    truncated normal value give both columns.

    The draws are generated in chunks of 250, and chunk ``c`` (numbered from
    1) reads its uniform numbers from ``uniforms(c)``: for every taxon, the
    numbers of the presence indicators and then the numbers of the truncated
    normal values, each in the order (cell, draw) with the cell index varying
    fastest.  Iterating over the object again returns the same draws.

    Parameters
    ----------
    m_std : ndarray, shape (n, pM)
        Standardized mediator columns.
    posterior : Posterior
        Conditional mediator distribution of the columns.
    column_center, column_scale : ndarray
        Standardization of the columns.
    draws : int
        Number of draws.
    uniforms : callable
        Source of the uniform numbers.
    """

    def __init__(
        self,
        m_std: FloatArray,
        posterior: Posterior | None,
        column_center: FloatArray,
        column_scale: FloatArray,
        draws: int,
        uniforms: UniformSource,
    ) -> None:
        self.m_std = np.asarray(m_std, dtype=np.float64)
        self.n_draws = max(1, int(draws))
        self.chunk = min(_CHUNK, self.n_draws)
        self.n_chunks = int(math.ceil(self.n_draws / self.chunk))
        self.uniforms = uniforms
        pm = self.m_std.shape[1]
        usable = np.zeros(pm, dtype=bool) if posterior is None else posterior.usable()
        self.n_integrated_columns = int(np.sum(usable))
        self.mean_rho = math.nan
        self.blocks: list[_Block] = []
        if posterior is None or not np.any(usable):
            return
        is_prev = posterior.part == "prevalence"
        scale = np.where(np.isfinite(column_scale) & (column_scale > 0), column_scale, 1.0)
        center = np.where(np.isfinite(column_center), column_center, 0.0)
        rho_sum = 0.0
        rho_cells = 0
        seen: list[int] = []
        for tx in posterior.taxon[usable]:
            if int(tx) in seen:
                continue
            seen.append(int(tx))
            cols = np.flatnonzero(usable & (posterior.taxon == tx))
            src = cols[0]
            rho = posterior.rho[:, src]
            mu_latent = posterior.mu_latent[:, src]
            kappa = posterior.kappa[:, src]
            zero_cell = ~posterior.detected[:, src] & np.isfinite(rho)
            rho_sum += float(np.sum(rho[zero_cell])) * cols.size
            rho_cells += int(np.sum(zero_cell)) * cols.size
            with np.errstate(invalid="ignore"):
                vary = zero_cell & (rho > 0) & np.isfinite(mu_latent) & np.isfinite(kappa)
            if not np.any(vary):
                continue
            idx = np.flatnonzero(vary)
            self.blocks.append(
                _Block(
                    idx,
                    rho[idx],
                    mu_latent[idx],
                    kappa[idx],
                    float(posterior.sigma[src]),
                    cols,
                    is_prev[cols],
                    center[cols],
                    scale[cols],
                )
            )
        if rho_cells > 0:
            self.mean_rho = rho_sum / rho_cells

    def chunk_draws(self, ci: int) -> FloatArray:
        """Draws of chunk ``ci`` (from 1) as an array of shape (size, n, pM)."""
        first = (ci - 1) * self.chunk
        size = min(self.chunk, self.n_draws - first)
        out = np.broadcast_to(self.m_std, (size,) + self.m_std.shape).copy()
        if not self.blocks:
            return out
        stream = self.uniforms(ci)
        for bl in self.blocks:
            m = bl.idx.size
            u_draw = np.asarray(stream(m * size), dtype=np.float64).reshape(size, m)
            z_unif = np.asarray(stream(m * size), dtype=np.float64).reshape(size, m)
            active = u_draw < bl.rho[None, :]
            z_draw = truncated_normal(z_unif, np.broadcast_to(bl.kappa, (size, m)))
            v_abund = active * (bl.mu_latent[None, :] + bl.sigma * z_draw)
            v_prev = active.astype(np.float64)
            for q, col in enumerate(bl.cols):
                value = v_prev if bl.is_prev[q] else v_abund
                out[:, bl.idx, col] = (value - bl.center[q]) / bl.scale[q]
        return out

    def __iter__(self) -> Iterator[FloatArray]:
        for ci in range(1, self.n_chunks + 1):
            yield self.chunk_draws(ci)


def binomial_parts(
    y: FloatArray, x: FloatArray, pd_: int, a0: float, beta: FloatArray, draws: DrawDesign
) -> dict[str, FloatArray]:
    """Integrated binary response probability and its derivative.

    Returns ``pbar`` (mean probability), ``wbar`` (mean of ``p (1 - p)``),
    ``pdot`` (mean of ``p (1 - p)`` times the design row) and ``resid``.
    """
    n, p = x.shape
    d = x[:, :pd_]
    eta_fixed = d @ beta[:pd_] + a0
    beta_med = beta[pd_:]
    pbar = np.zeros(n)
    wbar = np.zeros(n)
    pdot_med = np.zeros((n, p - pd_))
    for v in draws:
        eta = eta_fixed[None, :] + v @ beta_med
        eta = np.minimum(np.maximum(eta, -30.0), 30.0)
        pb = plogis(eta)
        wb = pb * (1.0 - pb)
        pbar += np.sum(pb, axis=0)
        wbar += np.sum(wb, axis=0)
        pdot_med += np.einsum("bn,bnk->nk", wb, v)
    b = draws.n_draws
    pbar /= b
    wbar /= b
    pdot = np.column_stack([wbar[:, None] * d, pdot_med / b])
    return {"pbar": pbar, "wbar": wbar, "pdot": pdot, "resid": y - pbar}


def ordinal_parts(
    x: FloatArray, pd_: int, beta: FloatArray, cutpoints: FloatArray, draws: DrawDesign
) -> dict[str, Any]:
    """Integrated ordinal category probabilities and their derivatives.

    With ``gamma_ik = expit(a_k - eta_i)`` and ``a_ik = gamma_ik (1 -
    gamma_ik)`` at a draw, the category probability is the mean of
    ``gamma_ik - gamma_{i,k-1}``, its derivative with respect to a slope is the
    mean of ``(a_{i,k-1} - a_ik)`` times the design value, and its derivative
    with respect to cutpoint ``l`` is the mean of ``a_il {1(l = k) - 1(l = k -
    1)}``.  Returns ``pbar`` (n by K), ``g`` (K by n by q, the cutpoint
    coordinates first) and ``w_eta``, the integrated information for the
    linear predictor.
    """
    n, p = x.shape
    pm = p - pd_
    k_cat = cutpoints.size + 1
    n_cut = k_cat - 1
    q = n_cut + p
    d = x[:, :pd_]
    eta_fixed = d @ beta[:pd_]
    beta_med = beta[pd_:]
    pbar = np.zeros((n, k_cat))
    g_eta = np.zeros((n, k_cat))
    g_med = np.zeros((k_cat, n, pm))
    a_sum = np.zeros((n, k_cat + 1))
    for v in draws:
        eta = eta_fixed[None, :] + v @ beta_med
        eta = np.minimum(np.maximum(eta, -30.0), 30.0)
        size = eta.shape[0]
        gam = np.zeros((size, n, k_cat + 1))
        gam[:, :, k_cat] = 1.0
        for k in range(n_cut):
            gam[:, :, k + 1] = plogis(cutpoints[k] - eta)
        av = gam * (1.0 - gam)
        av[:, :, 0] = 0.0
        av[:, :, k_cat] = 0.0
        dpi = av[:, :, :-1] - av[:, :, 1:]
        pbar += np.sum(gam[:, :, 1:] - gam[:, :, :-1], axis=0)
        g_eta += np.sum(dpi, axis=0)
        a_sum += np.sum(av, axis=0)
        g_med += np.einsum("bnk,bnm->knm", dpi, v)
    b = draws.n_draws
    pbar /= b
    g_eta /= b
    g = np.zeros((k_cat, n, q))
    for k in range(k_cat):
        g[k][:, n_cut : n_cut + pd_] = g_eta[:, k][:, None] * d
        g[k][:, n_cut + pd_ :] = g_med[k] / b
        if k < n_cut:
            g[k][:, k] += a_sum[:, k + 1] / b
        if k >= 1:
            g[k][:, k - 1] -= a_sum[:, k] / b
    pbar = np.where(~np.isfinite(pbar) | (pbar < 1e-8), 1e-8, pbar)
    pbar = pbar / np.sum(pbar, axis=1)[:, None]
    w_eta = np.sum(g_eta**2 / pbar, axis=1)
    return {"pbar": pbar, "g": g, "w_eta": w_eta, "K": k_cat, "n_cut": n_cut, "q": q}


def _nodewise(
    response: FloatArray,
    predictors: FloatArray,
    weights: FloatArray,
    penalty: FloatArray,
    lam: float,
    intercept: bool,
) -> tuple[FloatArray, FloatArray] | None:
    """One node-wise lasso: the residual of the response and the coefficients."""
    if float(np.sum(penalty)) <= 0:
        penalty = np.ones(penalty.size)
        lam = 0.0
    try:
        fit = glmnet(
            predictors,
            response,
            lambda_=lam,
            weights=weights,
            penalty_factor=penalty,
            standardize=True,
            intercept=intercept,
        )
    except GlmnetError:
        return None
    coefs = fit.beta[:, 0]
    return response - (fit.a0[0] + predictors @ coefs), coefs


def debiased_integrated_glm(
    y: FloatArray,
    x: FloatArray,
    pd_: int,
    a0: float,
    beta: FloatArray,
    cutpoints: FloatArray | None,
    family: str,
    posterior: Posterior,
    column_center: FloatArray,
    column_scale: FloatArray,
    lam_node: float,
    draws: int,
    uniforms: UniformSource | None,
    ordinal_variance: str,
    work: _Work,
    degenerate: NDArray[np.bool_],
    common: dict[str, Any],
    extra: dict[str, Any],
) -> Step2Fit:
    """De-sparsified estimates of the binary or ordinal response model.

    The anchor ``(a0, beta)`` (with the cutpoints for the ordinal response, in
    the convention ``P(Y <= k) = expit(a_k - x'beta)``) is kept, and the
    response probabilities, the score and the information of the one-step
    correction are integrated over the conditional mediator distribution.
    """
    from . import rcompat
    from .step2 import Step2Fit, ordinal_variance_factor

    n, p = x.shape
    pm = p - pd_
    if uniforms is None:
        uniforms = rcompat.r_integration_uniforms(1)
    extra["uniforms"] = uniforms
    extra["draws"] = draws
    design = DrawDesign(x[:, pd_:], posterior, column_center, column_scale, draws, uniforms)
    diagnostics = {
        "draws": design.n_draws,
        "n_integrated_columns": design.n_integrated_columns,
        "mean_rho": design.mean_rho,
    }
    beta_pen = beta[pd_:]
    decorrelated = np.full((n, pm), np.nan)
    score_effect = np.full((n, pm), np.nan)
    score_denominator = np.full(pm, np.nan)
    ord_df: float | None = None
    ord_factor: float | None = None

    def finish(covariance: FloatArray) -> Step2Fit:
        extra.update(
            decorrelated=decorrelated,
            score_effect=score_effect,
            score_denominator=score_denominator,
        )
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
            covariance=covariance,
            converged=bool(np.all(work.stable | degenerate)),
            integrated_diagnostics=diagnostics,
            ordinal_variance_df=ord_df,
            ordinal_variance_factor=ord_factor,
            extra=extra,
            **common,
        )

    def record(mi: int, est: float, var_score: float, denom: float, share: float) -> None:
        se = math.sqrt(var_score) / abs(denom)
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
            and math.isfinite(var_score)
            and var_score > 0
        )
        work.stable[mi] = stable
        if not stable:
            work.failure_reason[mi] = "near_singular_score"

    if family == "binomial":
        parts = binomial_parts(y, x, pd_, a0, beta, design)
        pbar = parts["pbar"]
        w_raw = np.maximum(pbar * (1.0 - pbar), DBL_XMIN)
        wts = np.where(~np.isfinite(w_raw) | (w_raw < 1e-6), 1e-6, w_raw)
        resid = parts["resid"]
        q_mat = parts["pdot"] / w_raw[:, None]
        penalty = np.ones(p - 1)
        for mi in range(pm):
            if degenerate[mi]:
                continue
            col = pd_ + mi
            qk = q_mat[:, col]
            qrest = np.delete(q_mat, col, axis=1)
            nw = _nodewise(qk, qrest, wts, penalty, lam_node, intercept=True)
            if nw is None:
                work.failure_reason[mi] = "nodewise_fit_failed"
                continue
            zk, coefs = nw
            if coefs.size >= pd_:
                work.columns["node_input_coef"][mi] = coefs[0]
                work.columns["node_nuisance_l1"][mi] = float(np.sum(np.abs(coefs[:pd_])))
            weighted_mean = float(np.sum(wts * qk) / np.sum(wts))
            weighted_variance = float(np.sum(wts * (qk - weighted_mean) ** 2))
            share = float(np.sum(wts * zk**2)) / max(weighted_variance, DBL_EPSILON)
            score_eff = zk * resid
            denom = float(np.sum(wts * zk * qk))
            work.columns["denominator0"][mi] = denom
            work.columns["denominator"][mi] = denom
            work.columns["denominator_ratio"][mi] = 1.0
            work.columns["node_residual_r2"][mi] = 1.0 - share
            decorrelated[:, mi] = zk
            score_effect[:, mi] = score_eff
            score_denominator[mi] = denom
            if not math.isfinite(denom) or abs(denom) < 1e-8:
                work.failure_reason[mi] = "near_zero_denominator"
                continue
            var_score = float(np.sum(zk**2 * wts))
            work.columns["score_variance"][mi] = var_score
            work.columns["score_variance_in_sample"][mi] = var_score
            work.columns["imputation_variance"][mi] = 0.0
            record(mi, beta[col] + float(np.sum(score_eff)) / denom, var_score, denom, share)
        with np.errstate(invalid="ignore", divide="ignore"):
            scaled = decorrelated * np.sqrt(wts)[:, None]
            cov = scaled.T @ scaled / np.outer(score_denominator, score_denominator)
        extra.update(engine="integrated_binomial", q=q_mat, wts=wts, resid=resid, pbar=pbar)
        return finish(cov)

    if cutpoints is None or cutpoints.size == 0:
        return finish(np.full((pm, pm), np.nan))
    levels = np.unique(y)
    k_cat = cutpoints.size + 1
    if levels.size != k_cat:
        return finish(np.full((pm, pm), np.nan))
    y_idx = np.searchsorted(levels, y)
    oparts = ordinal_parts(x, pd_, beta, cutpoints, design)
    pbar_o = oparts["pbar"]
    n_cut = oparts["n_cut"]
    sq = np.sqrt(pbar_o)
    g_stack = np.vstack([oparts["g"][k] / sq[:, k][:, None] for k in range(k_cat)])
    r_stack = np.concatenate(
        [((y_idx == k).astype(np.float64) - pbar_o[:, k]) / sq[:, k] for k in range(k_cat)]
    )
    unit_w = np.ones(g_stack.shape[0])
    factor, df = ordinal_variance_factor(n, n_cut, pd_, beta_pen, ordinal_variance)
    ord_df, ord_factor = df, factor
    design_scale = float(np.sum(oparts["w_eta"])) / g_stack.shape[0]
    if not math.isfinite(design_scale) or design_scale <= 0:
        design_scale = 1.0
    node_pen = np.concatenate([np.zeros(n_cut), np.ones(pd_), np.ones(pm - 1)])
    node_lam = lam_node * design_scale * float(np.sum(node_pen)) / node_pen.size
    for mi in range(pm):
        if degenerate[mi]:
            continue
        col = n_cut + pd_ + mi
        gk = g_stack[:, col]
        grest = np.delete(g_stack, col, axis=1)
        nw = _nodewise(gk, grest, unit_w, node_pen, node_lam, intercept=False)
        if nw is None:
            work.failure_reason[mi] = "nodewise_fit_failed"
            continue
        zk, coefs = nw
        if coefs.size >= n_cut + pd_:
            work.columns["node_input_coef"][mi] = coefs[n_cut]
            work.columns["node_nuisance_l1"][mi] = float(np.sum(np.abs(coefs[n_cut : n_cut + pd_])))
        share = float(np.sum(zk**2)) / max(float(np.sum(gk**2)), DBL_EPSILON)
        psi = np.sum((zk * r_stack).reshape(k_cat, n), axis=0)
        denom = float(np.sum(zk * gk))
        work.columns["denominator0"][mi] = denom
        work.columns["denominator"][mi] = denom
        work.columns["denominator_ratio"][mi] = 1.0
        work.columns["node_residual_r2"][mi] = 1.0 - share
        work.cutpoint_projection[mi] = True
        score_effect[:, mi] = psi
        score_denominator[mi] = denom
        if not math.isfinite(denom) or abs(denom) < 1e-8:
            work.failure_reason[mi] = "near_zero_denominator"
            continue
        var_outer = float(np.sum((psi - np.mean(psi)) ** 2))
        var_score = var_outer * factor
        work.columns["score_variance"][mi] = var_score
        work.columns["score_variance_in_sample"][mi] = var_outer
        work.columns["imputation_variance"][mi] = 0.0
        record(mi, beta[pd_ + mi] + float(np.sum(psi)) / denom, var_score, denom, share)
    with np.errstate(invalid="ignore", divide="ignore"):
        centred = score_effect - np.mean(score_effect, axis=0)[None, :]
        cov = centred.T @ centred * factor / np.outer(score_denominator, score_denominator)
    extra.update(
        engine="integrated_ordinal",
        g=g_stack,
        rstack=r_stack,
        pbar=pbar_o,
        w_eta=oparts["w_eta"],
        n_cut=n_cut,
        n_categories=k_cat,
        design_scale=design_scale,
        ordinal_factor=factor,
        cutpoints=cutpoints,
    )
    return finish(cov)
