"""The exposure coefficient of the Step-2 outcome model (the direct effect).

The coefficient is the exposure coefficient of the unpenalized refit of the
outcome model on the exposure, the covariates and the mediator columns of the
anchor's active set (the columns with a nonzero penalized coefficient), in
the model of the outcome type:

- continuous: least squares on the reconstructed columns;
- binary: the integrated Bernoulli likelihood, the outcome probability
  averaged over the draws of the active columns that Step 2 uses, solved by
  Newton's method; the logistic regression on the reconstructed columns when
  no active column has a usable conditional distribution or the iteration
  fails;
- ordinal: the proportional-odds model on the reconstructed columns;
- count: the quasi-Poisson fit at the exact two-part moment of the columns
  of the reported pairs (the plug-in quasi-Poisson fit when none of them has
  a usable conditional distribution).

The standard error is the sandwich standard error ``B (sum_i s_i s_i') B``
with ``s_i`` the score of sample ``i`` and ``B`` the inverse information; the
model-based standard error is reported beside it.  The influence values of
the coefficient (the exposure coordinate of ``s_i' B``) are used by the
effect estimates.  A refit whose coefficients exceed 30 in absolute value on
the logit or log scale, or whose standard error is not in ``(0, 30)``, is
treated as failed; the de-sparsified exposure coefficient is then used.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._glm import GlmError, glm_fit
from ._glmnet import GlmnetError, glmnet
from ._linalg import lm_fit, lm_wfit, qr_solve, solve_checked
from ._polr import PolrError, polr
from ._rmath import plogis, two_sided_normal_p
from .step2 import Bundle, Posterior, Step2Fit, ordinal_cutpoint_scores
from .step2_exact_moment import exact_anchor, exact_mean
from .step2_integrated import DrawDesign

FloatArray = NDArray[np.float64]


@dataclass
class DirectEffect:
    """The exposure coefficient of the outcome model.

    Attributes
    ----------
    table : dict
        ``estimate``, ``se`` (sandwich), ``se_model``, ``statistic``, ``p``,
        ``variance_method``, ``method`` (``"post_lasso"`` or
        ``"desparsified_fallback"``), ``n_columns`` (number of mediator
        columns of the refit), ``nodewise``, ``lasso_coef`` (the anchor's
        exposure coefficient), ``denominator`` and ``design``.
    influence : ndarray or None
        Influence value of every sample (refit).
    score_effect : ndarray or None
        Decorrelated score of every sample (de-sparsified coefficient).
    denominator : float
        Denominator of the de-sparsified coefficient.
    engine : str
        Model of the refit.
    coefficients : ndarray or None
        Coefficients of the refit.
    active : ndarray of int
        One-based mediator columns of the refit.
    """

    table: dict[str, Any]
    influence: FloatArray | None = None
    score_effect: FloatArray | None = None
    denominator: float = math.nan
    engine: str = "none"
    coefficients: FloatArray | None = None
    active: NDArray[np.intp] = field(default_factory=lambda: np.zeros(0, dtype=np.intp))


def _empty_table(method: str) -> dict[str, Any]:
    return {
        "estimate": math.nan,
        "se": math.nan,
        "se_model": math.nan,
        "statistic": math.nan,
        "p": math.nan,
        "variance_method": None,
        "method": method,
        "n_columns": None,
        "nodewise": None,
        "lasso_coef": math.nan,
        "denominator": math.nan,
        "design": None,
    }


def _sandwich(s: FloatArray, b: FloatArray, iz: int, phi: float = 1.0) -> dict[str, Any]:
    v = b @ (s.T @ s) @ b
    return {
        "se": math.sqrt(max(float(v[iz, iz]), 0.0)),
        "se_model": math.sqrt(max(phi * float(b[iz, iz]), 0.0)),
        "influence": s @ b[:, iz],
    }


def _newton(
    score: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    maxit: int = 100,
    tol: float = 1e-9,
) -> tuple[FloatArray, FloatArray] | None:
    """Newton solution of ``sum_i S_i(par) = 0`` with a numerical Jacobian."""
    par = np.array(start, dtype=np.float64, copy=True)
    g = np.sum(score(par), axis=0)
    if not np.all(np.isfinite(g)):
        return None
    jac = np.zeros((par.size, par.size))
    for _ in range(maxit):
        q = par.size
        jac = np.zeros((q, q))
        for col in range(q):
            h = 1e-6 * max(1.0, abs(par[col]))
            pp = par.copy()
            pp[col] = par[col] + h
            pm = par.copy()
            pm[col] = par[col] - h
            jac[:, col] = (np.sum(score(pp), axis=0) - np.sum(score(pm), axis=0)) / (2 * h)
        step = solve_checked(jac, g)
        if step is None or not np.all(np.isfinite(step)):
            return None
        a = 1.0
        ok = False
        par_try = par
        g_try = g
        for _ in range(30):
            par_try = par - a * step
            g_try = np.sum(score(par_try), axis=0)
            if np.all(np.isfinite(g_try)) and float(np.sum(g_try**2)) <= float(np.sum(g**2)):
                ok = True
                break
            a /= 2.0
        if not ok:
            break
        par = par_try
        g = g_try
        if float(np.max(np.abs(g))) < tol:
            break
    return par, jac


def _summary_glm(x: FloatArray, y: FloatArray, family: str, iz: int) -> tuple[float, float]:
    """Estimate and standard error of one coefficient as ``summary.glm`` reports them."""
    g = glm_fit(x, y, family)
    cov = g.covariance_unscaled()
    if family == "binomial":
        dispersion = 1.0
    else:
        mu = g.fitted_values
        var = mu if family == "quasipoisson" else np.ones_like(mu)
        df_r = y.size - g.rank
        dispersion = float(np.sum((y - mu) ** 2 / var)) / df_r if df_r > 0 else math.nan
    return float(g.coefficients[iz]), math.sqrt(dispersion * cov[iz, iz])


def _ordinal_levels(y: FloatArray) -> tuple[NDArray[np.intp], int]:
    levels = np.unique(y)
    return (np.searchsorted(levels, y) + 1).astype(np.intp), int(levels.size)


def empty_family_direct(bundle: Bundle, family: str) -> DirectEffect:
    """Exposure coefficient of the unpenalized outcome model on ``(1, exposure, covariates)``."""
    y = np.asarray(bundle.y, dtype=np.float64)
    d = np.asarray(bundle.d, dtype=np.float64)
    keep = np.isfinite(y) & np.all(np.isfinite(d), axis=1)
    y = y[keep]
    d = d[keep]
    out = _empty_table("empty_family")
    out.update(variance_method="model_based", n_columns=0, nodewise="none")
    try:
        if family == "ordinal":
            y_idx, k_cat = _ordinal_levels(y)
            fit = polr(d, y_idx, k_cat)
            if 0 in fit.kept:
                vc = fit.vcov()
                iz = int(np.flatnonzero(fit.kept == 0)[0])
                out["estimate"] = float(fit.coefficients[iz])
                out["se"] = math.sqrt(vc[iz, iz])
        else:
            glm_family = {"binomial": "binomial", "quasipoisson": "quasipoisson"}.get(
                family, "gaussian"
            )
            est, se = _summary_glm(np.column_stack([np.ones(y.size), d]), y, glm_family, 1)
            out["estimate"] = est
            out["se"] = se
    except (GlmError, PolrError, np.linalg.LinAlgError, ValueError):
        pass
    if math.isfinite(out["estimate"]) and math.isfinite(out["se"]) and out["se"] > 0:
        out["statistic"] = out["estimate"] / out["se"]
        out["p"] = float(two_sided_normal_p(out["statistic"]))
    return DirectEffect(out, engine="none")


def _exact_residual(
    response: FloatArray,
    predictors: FloatArray,
    n: int,
    weights: FloatArray | None = None,
    intercept: bool = True,
) -> tuple[FloatArray, FloatArray] | None:
    xn = np.column_stack([np.ones(predictors.shape[0]), predictors]) if intercept else predictors
    if xn.shape[1] >= n - 1:
        return None
    try:
        f = lm_fit(xn, response) if weights is None else lm_wfit(xn, response, weights)
    except (ValueError, np.linalg.LinAlgError):
        return None
    cf = np.where(np.isnan(f.coefficients), 0.0, f.coefficients)
    if not np.all(np.isfinite(cf)):
        return None
    return response - xn @ cf, cf


def _glmnet_residual(
    response: FloatArray,
    predictors: FloatArray,
    lam: float,
    weights: FloatArray | None = None,
    penalty: FloatArray | None = None,
    intercept: bool = True,
) -> FloatArray | None:
    if penalty is not None and float(np.sum(penalty)) <= 0:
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
    return response - (fit.a0[0] + predictors @ fit.beta[:, 0])


def desparsified_direct(step2: Step2Fit) -> DirectEffect:
    """The de-sparsified exposure coefficient (used when the refit fails)."""
    out = _empty_table("desparsified")
    ex = step2.extra
    engine = ex.get("engine")
    if engine is None:
        return DirectEffect(out, engine="none")
    x = ex["x"]
    pd_ = int(ex["pd"])
    pm = x.shape[1] - pd_
    n = x.shape[0]
    out["n_columns"] = pm
    lam_node = float(ex["lam_node"])
    beta = np.asarray(step2.initial_beta, dtype=np.float64)
    out["lasso_coef"] = float(beta[0])
    psi: FloatArray | None = None
    denom = math.nan
    var_score = math.nan
    nodewise = "penalized"

    def none() -> DirectEffect:
        return DirectEffect(out, engine=str(engine))

    if engine == "gaussian":
        xk = x[:, 0]
        xrest = x[:, 1:]
        exr = _exact_residual(xk, xrest, n)
        if exr is not None:
            zk = exr[0]
            nodewise = "unpenalized"
        else:
            zr = _glmnet_residual(xk, xrest, lam_node)
            if zr is None:
                return none()
            zk = zr
        denom = float(np.sum(zk * xk))
        psi = zk * ex["eps"]
        var_score = float(ex["sigma2_eps"] * np.sum(zk**2) + np.sum(zk**2 * ex["sigma2_imp"]))
        out["variance_method"] = "model_based"
    elif engine == "glm":
        score_x = ex["score_x"]
        wts = ex["wts"]
        xk = score_x[:, 0]
        xrest = score_x[:, 1:]
        exr = _exact_residual(xk, xrest, n, weights=wts)
        if exr is not None:
            zk = exr[0]
            nodewise = "unpenalized"
        else:
            zr = _glmnet_residual(xk, xrest, lam_node, weights=wts, penalty=np.ones(pd_ + pm - 1))
            if zr is None:
                return none()
            zk = zr
        score = zk * ex["resid"]
        psi = score
        denom = float(np.sum(wts * zk * xk))
        cs = ex["cutpoint_scores"]
        if ex["family"] == "ordinal" and cs.shape[1] > 0:
            cut_info = cs.T @ cs / n
            cut_cov = cs.T @ score / n
            cut_coef = qr_solve(cut_info, cut_cov)
            if cut_coef is not None and np.all(np.isfinite(cut_coef)):
                psi = score - cs @ cut_coef
                denom = denom - float(cut_cov @ cut_coef) * n
        if ex["family"] == "ordinal" or ex["use_empirical"]:
            var_score = float(np.sum((psi - np.mean(psi)) ** 2))
            out["variance_method"] = "empirical"
            if ex["use_empirical"] and ex["variance_method"] == "cf_full" and ex["fold_working"]:
                contrib = np.full(n, np.nan)
                for fw in ex["fold_working"]:
                    tr, te = fw["tr"], fw["te"]
                    x_tr = score_x[tr, 1:]
                    x_te = score_x[te, 1:]
                    g_te = None
                    if nodewise == "unpenalized" and x_tr.shape[1] + 1 < tr.size - 1:
                        exf = _exact_residual(score_x[tr, 0], x_tr, tr.size, weights=fw["w_tr"])
                        if exf is not None:
                            g_te = np.column_stack([np.ones(te.size), x_te]) @ exf[1]
                    if g_te is None:
                        try:
                            nfc = glmnet(
                                x_tr,
                                score_x[tr, 0],
                                lambda_=lam_node,
                                weights=fw["w_tr"],
                                standardize=True,
                                intercept=True,
                            )
                        except GlmnetError:
                            continue
                        g_te = nfc.a0[0] + x_te @ nfc.beta[:, 0]
                    contrib[te] = (score_x[te, 0] - g_te) * fw["r_te"]
                nobs = int(np.sum(~np.isnan(contrib)))
                if nobs >= 0.5 * n:
                    v_cf = float(np.nansum((contrib - np.nanmean(contrib)) ** 2) * (n / nobs))
                    if math.isfinite(v_cf) and v_cf > 0:
                        var_score = v_cf
                        out["variance_method"] = "cf_full"
            if ex["family"] == "ordinal":
                var_score = var_score * float(ex["ordinal_factor"])
        else:
            var_score = float(np.sum(zk**2 * wts) + np.sum(zk**2 * wts**2 * ex["sigma2_imp"]))
            out["variance_method"] = "model_based"
    elif engine == "integrated_binomial":
        q = ex["q"]
        wts = ex["wts"]
        qk = q[:, 0]
        qrest = q[:, 1:]
        exr = _exact_residual(qk, qrest, n, weights=wts)
        if exr is not None:
            zk = exr[0]
            nodewise = "unpenalized"
        else:
            zr = _glmnet_residual(qk, qrest, lam_node, weights=wts, penalty=np.ones(pd_ + pm - 1))
            if zr is None:
                return none()
            zk = zr
        psi = zk * ex["resid"]
        denom = float(np.sum(wts * zk * qk))
        var_score = float(np.sum(zk**2 * wts))
        out["variance_method"] = "model_based"
    elif engine == "integrated_ordinal":
        g = ex["g"]
        n_cut = int(ex["n_cut"])
        col = n_cut
        gk = g[:, col]
        grest = np.delete(g, col, axis=1)
        exr = _exact_residual(gk, grest, n, intercept=False)
        if exr is not None:
            zk = exr[0]
            nodewise = "unpenalized"
        else:
            node_pen = np.concatenate([np.zeros(n_cut), np.ones(pd_ - 1), np.ones(pm)])
            node_lam = (
                lam_node * float(ex["design_scale"]) * float(np.sum(node_pen)) / node_pen.size
            )
            zr = _glmnet_residual(
                gk, grest, node_lam, weights=np.ones(g.shape[0]), penalty=node_pen, intercept=False
            )
            if zr is None:
                return none()
            zk = zr
        k_cat = int(ex["n_categories"])
        psi = np.sum((zk * ex["rstack"]).reshape(k_cat, n), axis=0)
        denom = float(np.sum(zk * gk))
        var_score = float(np.sum((psi - np.mean(psi)) ** 2)) * float(ex["ordinal_factor"])
        out["variance_method"] = "empirical_df"
    else:
        return none()
    out["denominator"] = denom
    out["nodewise"] = nodewise
    if out["variance_method"] == "model_based" and psi is not None:
        var_score = float(np.sum((psi - np.mean(psi)) ** 2))
        out["variance_method"] = "empirical"
    if math.isfinite(denom) and abs(denom) >= 1e-8 and math.isfinite(var_score) and var_score > 0:
        assert psi is not None
        out["estimate"] = float(beta[0] + np.sum(psi) / denom)
        out["se"] = math.sqrt(var_score) / abs(denom)
        out["statistic"] = out["estimate"] / out["se"]
        out["p"] = float(two_sided_normal_p(out["statistic"]))
    return DirectEffect(out, score_effect=psi, denominator=denom, engine=str(engine))


def _plugin_glm(
    xr: FloatArray, y: FloatArray, glm_family: str, label: str, iz: int
) -> dict[str, Any] | None:
    try:
        g = glm_fit(xr, y, glm_family)
    except GlmError:
        return None
    if not np.all(np.isfinite(g.coefficients)):
        return None
    mu = g.fitted_values
    s = xr * (y - mu)[:, None]
    b = solve_checked((xr * np.sqrt(g.weights)[:, None]).T @ (xr * np.sqrt(g.weights)[:, None]))
    if b is None:
        return None
    n = y.size
    if glm_family == "binomial":
        phi = 1.0
    else:
        var = mu if glm_family == "quasipoisson" else np.ones_like(mu)
        phi = float(np.sum((y - mu) ** 2 / var)) / max(n - xr.shape[1], 1)
    return {
        "est": float(g.coefficients[iz]),
        "sw": _sandwich(s, b, iz, phi),
        "engine": label,
        "coef": g.coefficients,
    }


def direct_effect(
    step2: Step2Fit,
    bundle: Bundle,
    family: str,
    reported: NDArray[np.intp] | None = None,
) -> DirectEffect:
    """The direct effect of the fit by the post-lasso refit.

    Parameters
    ----------
    step2 : Step2Fit
        The Step-2 fit.
    bundle : Bundle
        The reconstructed design of the fit.
    family : {"gaussian", "binomial", "ordinal", "quasipoisson"}
        Outcome model.
    reported : ndarray of int, optional
        One-based mediator columns of the reported pairs (read for the count
        outcome).

    Returns
    -------
    DirectEffect
    """
    out = _empty_table("post_lasso")
    out["variance_method"] = "sandwich"
    ex = step2.extra
    if ex.get("engine") is None:
        res = empty_family_direct(bundle, family)
        res.table["method"] = "post_lasso"
        return res
    keep = step2.analysis_keep
    if keep is None or keep.size == 0:
        keep = np.ones(bundle.y.size, dtype=bool)
    rows = np.flatnonzero(keep)
    y = np.asarray(bundle.y, dtype=np.float64)[rows]
    d = np.asarray(bundle.d, dtype=np.float64)[rows]
    m_raw = np.asarray(bundle.m, dtype=np.float64)[rows]
    n = y.size
    pd_ = d.shape[1]
    pm = m_raw.shape[1]
    beta_anchor = np.asarray(step2.initial_beta, dtype=np.float64)
    a0 = float(step2.initial_a0)
    active = np.flatnonzero(beta_anchor[pd_ : pd_ + pm] != 0).astype(np.intp)
    out["design"] = "anchor_active"
    if family == "quasipoisson" and reported is not None:
        rep = np.unique(np.asarray(reported, dtype=np.intp)) - 1
        active = rep[(rep >= 0) & (rep < pm)].astype(np.intp)
        out["design"] = "reported"
    n_act = active.size
    out["n_columns"] = int(n_act)
    out["lasso_coef"] = float(beta_anchor[0])
    iz = 1
    xr = np.column_stack([np.ones(n), d, m_raw[:, active]])
    posterior: Posterior = ex["posterior"]
    usable = posterior.usable()[active] if n_act else np.zeros(0, dtype=bool)

    r: dict[str, Any] | None = None
    if family == "gaussian":
        r = _plugin_glm(xr, y, "gaussian", "lm", iz)
    elif family == "binomial":
        if np.any(usable):
            x_std = ex["x"]
            design = DrawDesign(
                x_std[:, pd_:],
                posterior,
                step2.column_center,
                step2.column_scale,
                int(ex["draws"]),
                ex["uniforms"],
            )
            bd = design.n_draws
            va = np.zeros((n_act, n, bd))
            b0 = 0
            for chunk in design:
                size = chunk.shape[0]
                va[:, :, b0 : b0 + size] = np.transpose(chunk[:, :, active], (2, 1, 0))
                b0 += size
            xf = np.column_stack([np.ones(n), d])

            def score(par: FloatArray) -> FloatArray:
                eta = (xf @ par[: pd_ + 1])[:, None] + np.tensordot(par[pd_ + 1 :], va, axes=(0, 0))
                with np.errstate(over="ignore"):
                    p_mat = 1.0 / (1.0 + np.exp(-eta))
                pbar = np.minimum(np.maximum(np.mean(p_mat, axis=1), 1e-12), 1 - 1e-12)
                w_mat = p_mat * (1.0 - p_mat)
                g = (y - pbar) / (pbar * (1.0 - pbar))
                s = np.zeros((n, par.size))
                s[:, : pd_ + 1] = xf * (g * np.mean(w_mat, axis=1))[:, None]
                for qq in range(n_act):
                    s[:, pd_ + 1 + qq] = g * np.mean(w_mat * va[qq], axis=1)
                return s

            start = np.concatenate([[a0], beta_anchor[:pd_], beta_anchor[pd_ + active]])
            nt = _newton(score, start)
            if nt is not None:
                par, jac = nt
                b = solve_checked(-jac)
                if b is not None and np.all(np.isfinite(b)):
                    s = score(par)
                    r = {
                        "est": float(par[iz]),
                        "sw": _sandwich(s, b, iz, 1.0),
                        "engine": "integrated_binomial",
                        "coef": par,
                    }
        if r is None:
            r = _plugin_glm(xr, y, "binomial", "glm_plugin", iz)
    elif family == "quasipoisson":
        if np.any(usable):
            m_std = ex["x"][:, pd_ + active]
            post_a = posterior.cols(active)
            cen = step2.column_center[active]
            sca = step2.column_scale[active]
            b0v = np.concatenate([[a0], beta_anchor[:pd_], beta_anchor[pd_ + active]])
            all_rows = np.arange(n)
            try:
                b_hat, _ = exact_anchor(b0v, y, d, m_std, post_a, cen, sca, 0.0, all_rows)
            except (GlmError, GlmnetError, ValueError, FloatingPointError):
                b_hat = None
            if b_hat is not None and np.all(np.isfinite(b_hat)):
                mm = exact_mean(b_hat, d, m_std, post_a, cen, sca, all_rows)
                xs = np.column_stack([np.ones(n), d, mm.h])
                mu = mm.mu
                sq = np.sqrt(mu)[:, None]
                b = solve_checked((xs * sq).T @ (xs * sq))
                if b is not None and np.all(np.isfinite(b)):
                    s = xs * (y - mu)[:, None]
                    phi = float(np.sum((y - mu) ** 2 / mu)) / max(n - xs.shape[1], 1)
                    r = {
                        "est": float(b_hat[iz]),
                        "sw": _sandwich(s, b, iz, phi),
                        "engine": "exact_quasipoisson",
                        "coef": b_hat,
                    }
        if r is None:
            r = _plugin_glm(xr, y, "quasipoisson", "glm_plugin", iz)
    else:
        xo = xr[:, 1:]
        y_idx, k_cat = _ordinal_levels(y)
        try:
            g = polr(xo, y_idx, k_cat)
        except (PolrError, np.linalg.LinAlgError):
            g = None
        # A column dropped by the starting regression changes the design of
        # the refit; such a refit is treated as failed.
        if g is not None and g.kept.size == xo.shape[1]:
            try:
                v = g.vcov()
            except np.linalg.LinAlgError:
                v = None
            if v is not None and np.all(np.isfinite(v)):
                cf = g.coefficients
                eta = xo @ cf
                gam = plogis(g.zeta[None, :] - eta[:, None])
                gam_full = np.column_stack([np.zeros(n), gam, np.ones(n)])
                pi_mat = gam_full[:, 1:] - gam_full[:, :-1]
                pi_mat = np.where(pi_mat < 1e-8, 1e-8, pi_mat)
                a_full = gam_full * (1.0 - gam_full)
                dpi = a_full[:, :-1] - a_full[:, 1:]
                ridx = (np.arange(n), y_idx - 1)
                r_eta = dpi[ridx] / pi_mat[ridx]
                cut_scores = ordinal_cutpoint_scores(y_idx, gam)
                s = np.column_stack([xo * r_eta[:, None], cut_scores])
                r = {
                    "est": float(cf[0]),
                    "sw": _sandwich(s, v, 0, 1.0),
                    "engine": "polr",
                    "coef": np.concatenate([cf, g.zeta]),
                }

    def sane(res: dict[str, Any] | None) -> bool:
        if res is None or not math.isfinite(res["est"]):
            return False
        if family == "gaussian":
            return True
        cf = np.asarray(res["coef"], dtype=np.float64)
        cf = cf[np.isfinite(cf)]
        se = res["sw"]["se"]
        return bool(np.max(np.abs(cf)) < 30) and math.isfinite(se) and 0 < se < 30

    if not sane(r):
        alt = desparsified_direct(step2)
        if math.isfinite(alt.table["estimate"]):
            alt.table["method"] = "desparsified_fallback"
            alt.table["n_columns"] = out["n_columns"]
            alt.table["lasso_coef"] = out["lasso_coef"]
            alt.table["design"] = out["design"]
            return alt
        return DirectEffect(out, active=active + 1)
    assert r is not None
    out["estimate"] = r["est"]
    out["se"] = r["sw"]["se"]
    out["se_model"] = r["sw"]["se_model"]
    if math.isfinite(out["se"]) and out["se"] > 0:
        out["statistic"] = out["estimate"] / out["se"]
        out["p"] = float(two_sided_normal_p(out["statistic"]))
    return DirectEffect(
        out,
        influence=np.asarray(r["sw"]["influence"], dtype=np.float64),
        engine=r["engine"],
        coefficients=np.asarray(r["coef"], dtype=np.float64),
        active=active + 1,
    )
