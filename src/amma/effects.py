"""Natural direct and indirect effects after an AMMA analysis.

For an exposure contrast ``z1`` versus ``z0`` the module estimates, on the
scale of the outcome mean, the indirect effect through each taxon of the
tested family with its abundance and presence components, the direct effect,
the total indirect effect, and the indirect effect through the reported taxa.

**Estimands.**  The mediator of taxon ``j`` is the pair ``V_j = (U_j, U_j
h_j)`` of its latent presence ``U_j`` and its latent log abundance given
presence ``h_j``, modeled by the Step-1 two-part model of the taxon; the taxa
are independent given the exposure and the covariates.  With ``Y(z, v)`` the
outcome under exposure ``z`` and mediator value ``v``, and ``V(z)`` the
mediators under exposure ``z``:

- ``NIE`` (taxon ``j``): ``E[Y(z1, V_j(z1), V_-j(z1))] - E[Y(z1, V_j(z0),
  V_-j(z1))]``;
- ``NIE_a`` and ``NIE_p``: the components of ``NIE`` in which the abundance
  given presence, and then the presence, are changed from ``z0`` to ``z1``;
  they sum to ``NIE``;
- ``NDE``: ``E[Y(z1, V(z0))] - E[Y(z0, V(z0))]``;
- ``TIE``: ``E[Y(z1, V(z1))] - E[Y(z1, V(z0))]``, jointly over the taxa of
  the tested family;
- ``OIE_selected``: the sum of ``NIE`` over the reported taxa (a taxon is
  reported when either of its parts is reported).

The expectations average over the covariates of the analyzed samples.  The
outcome mean is the mean of a continuous outcome, ``P(Y = 1)`` for a binary
outcome, ``E(Y)`` for a count outcome, and ``P(Y <= k)`` for each category
``k`` except the last of an ordinal outcome.

**Estimator.**  The exposure side of every taxon is its Step-1 two-part
model.  The outcome side is the mean function ``g^{-1}(a_0 + theta_Z z + x'
theta_X + sum_k beta_k v_k)``, with ``beta_k`` the de-sparsified coefficient
of column ``k`` (on the scale of the reconstructed column) for the reported
taxa and for the taxon whose own effect is evaluated, the anchor's penalized
coefficient for the other columns, ``theta_Z`` the exposure coefficient of
the post-lasso refit (:mod:`amma.direct`), and the intercept and covariate
coefficients (the cutpoints for an ordinal outcome) re-solved without
penalty so that the mean of the mean function at the reconstructed columns
equals the mean of the outcome.  The identity link is evaluated in closed
form; every other link by Monte Carlo integration with common random
numbers, ``draws`` draws per sample and taxon in chunks of 200, the chunk
``c`` generated from ``seed + c - 1``.  A column whose reconstructed values
vary far less than the draws of its own Step-1 model is held fixed with
coefficient zero.  A taxon with at most one detection in an exposure group,
whose fitted two-part model makes a present taxon undetectable in that
group, uses the hurdle exposure model, in which the exposure acts through
presence alone.

**Variance.**  The influence functions of the Step-1 estimates, of the
de-sparsified coefficients (scaled to their reported variances), of the
exposure coefficient of the refit, and of the re-solved intercept and
covariate block are combined by the delta method with the analytic gradients
of the effect functionals; the intervals are Wald intervals.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import rcompat
from ._linalg import lm_fit, solve_checked
from ._rmath import pnorm, qlogis, qnorm, r_median, r_sd
from ._table import Table, format_table
from .direct import DirectEffect
from .step1 import TaxonLikelihood, TransformedTaxonLikelihood, step1_scale
from .step2 import Posterior
from .step2_exact_moment import mediator_terms
from .step2_integrated import DrawDesign

FloatArray = NDArray[np.float64]

_FAMILY = {"continuous": "gaussian", "binary": "binary", "ordinal": "ordinal", "count": "count"}


def _expit(x: FloatArray) -> FloatArray:
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def _dexpit(x: FloatArray) -> FloatArray:
    p = _expit(x)
    return p * (1.0 - p)


def _ginv(x: FloatArray, tol: float = math.sqrt(np.finfo(float).eps)) -> FloatArray:
    u, d, vt = np.linalg.svd(np.asarray(x, dtype=np.float64))
    pos = d > max(tol * d[0], 0.0) if d.size else np.zeros(0, dtype=bool)
    if not np.any(pos):
        return np.zeros(x.shape[::-1])
    return vt.T[:, pos] @ ((1.0 / d[pos])[:, None] * u[:, pos].T)


def _solve_or_ginv(a: FloatArray) -> FloatArray:
    inv = solve_checked(a)
    return _ginv(a) if inv is None else inv


@dataclass
class EffectsResult:
    """Result of :func:`amma.effects`.

    Attributes
    ----------
    effects : Table
        One row per effect (and per category for an ordinal outcome):
        ``effect`` (``"NIE"``, ``"NIE_a"``, ``"NIE_p"``, ``"NDE"``, ``"TIE"``,
        ``"OIE_selected"``), ``taxon`` and ``j`` (taxon name and one-based
        index; missing for the effects that are not taxon-specific), ``cut``
        (the category ``k`` of ``P(Y <= k)``, 1 otherwise), ``estimate``,
        ``se``, ``lower``, ``upper``, ``in_family``, ``reported`` (whether the
        taxon is reported), ``n_reported`` (number of reported taxa) and
        ``exposure_model`` (``"two_part"`` or ``"hurdle"``).
    influence : ndarray, shape (n, effects)
        Influence value of every sample for every effect; the standard error
        is the square root of the column sum of squares.
    direct : dict
        The exposure coefficient of the post-lasso refit of the outcome model.
    parameters : dict
        The coefficients of the mean function.
    method : str
        ``"closed"`` (identity link) or ``"mc"`` (Monte Carlo integration).
    level, contrast, draws, seed
        The settings.
    """

    effects: Table
    influence: FloatArray
    direct: dict[str, Any]
    parameters: dict[str, Any]
    components: dict[str, Any]
    method: str
    level: float
    contrast: tuple[float, float]
    draws: int | None
    seed: int
    excluded_taxa: list[int]

    def __repr__(self) -> str:
        head = (
            f"EffectsResult: contrast {self.contrast[0]:g} versus {self.contrast[1]:g}, "
            f"{self.method} evaluation, level {self.level:g}"
        )
        cols = ("effect", "taxon", "cut", "estimate", "se", "lower", "upper")
        return head + "\n" + format_table(Table({c: self.effects[c] for c in cols}))


# ---------------------------------------------------------------------------
# Exposure-side model of a taxon with a detection-free exposure group
# ---------------------------------------------------------------------------


def _firth_logit(
    y: FloatArray, x: FloatArray, maxit: int = 50, tol: float = 1e-8
) -> FloatArray | None:
    b = np.zeros(x.shape[1])
    for _ in range(maxit):
        pi = _expit(x @ b)
        w = pi * (1.0 - pi)
        xw = x * np.sqrt(w)[:, None]
        inv = solve_checked(xw.T @ xw)
        if inv is None:
            return None
        hat = np.sum((x @ inv) * x, axis=1) * w
        u = np.sum(x * (y - pi + hat * (0.5 - pi))[:, None], axis=0)
        step = inv @ u
        a = 1.0
        while float(np.max(np.abs(a * step))) > 5 and a > 1e-3:
            a /= 2.0
        b = b + a * step
        if float(np.max(np.abs(a * step))) < tol:
            break
    if not np.all(np.isfinite(b)):
        return None
    return b


def _ridge_fit(
    delta: FloatArray,
    alpha: FloatArray,
    sigma: float,
    d: FloatArray,
    s_hat: FloatArray,
    oj: FloatArray,
    z: FloatArray,
    max_detections: int = 1,
    p_detect: float = 0.05,
    transformed: dict[str, Any] | None = None,
) -> tuple[FloatArray, FloatArray, float] | None:
    q = d.shape[1]
    rj = (oj > 0).astype(np.float64)
    arms = [np.flatnonzero(z == 0), np.flatnonzero(z == 1)]
    n_det = np.array([float(np.sum(rj[a])) for a in arms])
    sparse_arm = n_det <= max_detections
    if not np.any(sparse_arm) or np.all(sparse_arm):
        return None
    pi = _expit(d @ delta)
    if transformed is None:
        p_det = pnorm((d @ alpha + s_hat) / sigma)
    else:
        p_det = pnorm((d @ alpha - transformed["zeta"]) / sigma)
    flagged = False
    for k in np.flatnonzero(sparse_arm):
        a = arms[k]
        if a.size > 0 and r_median(p_det[a]) < p_detect and float(np.mean(pi[a])) > p_detect:
            flagged = True
    if not flagged:
        return None
    new_delta = _firth_logit(rj, d)
    if new_delta is None:
        return None
    det = rj == 1
    h = np.log(oj[det]) - s_hat[det] if transformed is None else transformed["w"][det]
    dx = np.delete(d[det], 1, axis=1)
    new_alpha = np.zeros(q)
    if int(np.sum(det)) > dx.shape[1]:
        coef = lm_fit(dx, h).coefficients
        rest = np.where(np.isfinite(coef), coef, 0.0)
        new_alpha[np.arange(q) != 1] = rest
        res = h - dx @ rest
        new_sigma = math.sqrt(max(float(np.sum(res**2)) / int(np.sum(det)), 1e-12))
    else:
        new_alpha[0] = float(np.mean(h))
        new_sigma = max(r_sd(h), 1e-6)
        if not math.isfinite(new_sigma):
            new_sigma = sigma
    return new_delta, new_alpha, new_sigma


def _hurdle_score(
    theta: FloatArray,
    oj: FloatArray,
    rj: FloatArray,
    d: FloatArray,
    s_hat: FloatArray,
    transformed: dict[str, Any] | None = None,
) -> tuple[FloatArray, FloatArray]:
    n, q = d.shape
    delta = theta[:q]
    alpha = theta[q : 2 * q]
    sigma = math.exp(theta[2 * q])
    pi = _expit(d @ delta)
    w = pi * (1.0 - pi)
    dw = d * np.sqrt(w)[:, None]
    inv = solve_checked(dw.T @ dw)
    hat = np.zeros(n) if inv is None else np.sum((d @ inv) * d, axis=1) * w
    s = np.zeros((n, 2 * q + 1))
    h = np.zeros((2 * q + 1, 2 * q + 1))
    s[:, :q] = d * (rj - pi + hat * (0.5 - pi))[:, None]
    h[:q, :q] = dw.T @ dw
    det = rj == 1
    with np.errstate(divide="ignore", invalid="ignore"):
        if transformed is None:
            r = np.where(det, np.log(np.maximum(oj, 1e-300)) - s_hat - d @ alpha, 0.0)
        else:
            r = np.where(det, transformed["w"] - d @ alpha, 0.0)
    s[:, q : 2 * q] = d * (det * r / sigma**2)[:, None]
    h[q : 2 * q, q : 2 * q] = d[det].T @ d[det] / sigma**2
    s[:, q + 1] = 0.0
    h[q + 1, :] = 0.0
    h[:, q + 1] = 0.0
    h[q + 1, q + 1] = 1.0
    s[:, 2 * q] = det * (r**2 / sigma**2 - 1.0)
    h[2 * q, 2 * q] = 2.0 * max(int(np.sum(det)), 1)
    return s, h


# ---------------------------------------------------------------------------
# The model of the effect functionals
# ---------------------------------------------------------------------------


@dataclass
class _Taxon:
    j: int
    exposure_model: str
    beta_a: float
    beta_p: float
    own_a: float
    own_p: float
    debiased_bg: bool
    col_a: int | None
    col_p: int | None
    pi1: FloatArray
    pi0: FloatArray
    mu1: FloatArray
    mu0: FloatArray
    d1: FloatArray
    d0: FloatArray
    sigma: float
    idx_delta: NDArray[np.intp]
    idx_alpha: NDArray[np.intp]
    idx_logsigma: int
    theta: FloatArray
    oj: FloatArray
    rj: FloatArray
    draws: dict[str, FloatArray] | None = None
    transformed: dict[str, Any] | None = None


@dataclass
class _Offset:
    value: Callable[[FloatArray], FloatArray]
    direction: Callable[[FloatArray, int], FloatArray] | None


def _solve_moment(
    score: Callable[[FloatArray], FloatArray],
    start: FloatArray,
    maxit: int = 100,
    tol: float = 1e-10,
) -> FloatArray:
    nu = np.array(start, dtype=np.float64, copy=True)
    g = np.sum(score(nu), axis=0)
    for _ in range(maxit):
        q = nu.size
        jac = np.zeros((q, q))
        for col in range(q):
            h = 1e-6 * max(1.0, abs(nu[col]))
            nu_p = nu.copy()
            nu_p[col] = nu[col] + h
            nu_m = nu.copy()
            nu_m[col] = nu[col] - h
            jac[:, col] = (np.sum(score(nu_p), axis=0) - np.sum(score(nu_m), axis=0)) / (2 * h)
        step = solve_checked(jac, g)
        if step is None or not np.all(np.isfinite(step)):
            step = _ginv(jac) @ g
        a = 1.0
        improved = False
        nu_try = nu
        g_try = g
        for _ in range(30):
            nu_try = nu - a * step
            g_try = np.sum(score(nu_try), axis=0)
            if np.all(np.isfinite(g_try)) and float(np.sum(g_try**2)) <= float(np.sum(g**2)):
                improved = True
                break
            a /= 2.0
        if not improved:
            break
        nu = nu_try
        g = g_try
        if float(np.max(np.abs(g))) < tol:
            break
    return nu


def _offset(
    family: str,
    extra: dict[str, Any],
    m_raw: FloatArray,
    m_std: FloatArray,
    posterior: Posterior,
    col_scale: FloatArray,
    col_center: FloatArray,
    z: FloatArray,
) -> _Offset:
    n, pm = m_raw.shape
    if family == "gaussian":
        return _Offset(
            value=lambda bt: m_raw @ bt[:pm] + bt[pm] * z,
            direction=lambda bt, col: m_raw[:, col] if col < pm else z,
        )
    if family == "count":

        def value(bt: FloatArray) -> FloatArray:
            tm = mediator_terms(bt[:pm] * col_scale, m_std, posterior, col_center, col_scale)
            return np.sum(tm.log_moment, axis=1) + float(np.sum(bt[:pm] * col_center)) + bt[pm] * z

        return _Offset(value=value, direction=None)
    usable = posterior.usable()
    bp = int(extra.get("draws", 2000))
    uniforms = extra.get("uniforms") or rcompat.r_integration_uniforms(1)
    vary: list[NDArray[np.intp]] = [np.zeros(0, dtype=np.intp) for _ in range(pm)]
    for k in np.flatnonzero(usable):
        rho = posterior.rho[:, k]
        with np.errstate(invalid="ignore"):
            v = (
                ~posterior.detected[:, k]
                & np.isfinite(rho)
                & (rho > 0)
                & np.isfinite(posterior.mu_latent[:, k])
                & np.isfinite(posterior.kappa[:, k])
            )
        vary[k] = np.flatnonzero(v)
    varying = [k for k in range(pm) if vary[k].size > 0]
    dev: dict[int, FloatArray] = {}
    if varying:
        design = DrawDesign(m_std, posterior, col_center, col_scale, bp, uniforms)
        bp = design.n_draws
        for k in varying:
            dev[k] = np.empty((vary[k].size, bp))
        b0 = 0
        for chunk in design:
            size = chunk.shape[0]
            for k in varying:
                dev[k][:, b0 : b0 + size] = chunk[:, vary[k], k].T
            b0 += size
        for k in varying:
            dev[k] = dev[k] - m_std[vary[k], k][:, None]

    def value_mc(bt: FloatArray) -> FloatArray:
        beta_std = bt[:pm] * col_scale
        out = np.repeat((m_raw @ bt[:pm] + bt[pm] * z)[:, None], bp, axis=1)
        for k in varying:
            if beta_std[k] == 0:
                continue
            out[vary[k], :] = out[vary[k], :] + beta_std[k] * dev[k]
        return out

    def direction_mc(bt: FloatArray, col: int) -> FloatArray:
        if col >= pm:
            return np.repeat(z[:, None], bp, axis=1)
        d = np.repeat(m_raw[:, col][:, None], bp, axis=1)
        if vary[col].size:
            d[vary[col], :] = d[vary[col], :] + col_scale[col] * dev[col]
        return d

    return _Offset(value=value_mc, direction=direction_mc)


def _nuisance(
    family: str,
    y: FloatArray,
    x: FloatArray,
    offset: _Offset,
    bt: FloatArray,
    extra: dict[str, Any],
) -> dict[str, Any]:
    n = y.size
    dn = np.column_stack([np.ones(n), x])
    off = offset.value(bt)
    cutpoints = None
    if family == "gaussian":
        nu = lm_fit(dn, y - off).coefficients

        def score(nu: FloatArray, off: FloatArray) -> FloatArray:
            return dn * (y - off - dn @ nu)[:, None]

        def fitted(nu: FloatArray, off: FloatArray) -> FloatArray:
            return off + dn @ nu

    elif family == "count":

        def fitted(nu: FloatArray, off: FloatArray) -> FloatArray:
            return np.exp(np.minimum(off + dn @ nu, 30.0))

        def score(nu: FloatArray, off: FloatArray) -> FloatArray:
            return dn * (y - fitted(nu, off))[:, None]

        start = np.concatenate(
            [[math.log(max(float(np.mean(y)), 1e-3)) - float(np.mean(off))], np.zeros(x.shape[1])]
        )
        nu = _solve_moment(lambda v: score(v, off), start)
    elif family == "binary":

        def fitted(nu: FloatArray, off: FloatArray) -> FloatArray:
            return np.mean(_expit(off + (dn @ nu)[:, None]), axis=1)

        def score(nu: FloatArray, off: FloatArray) -> FloatArray:
            return dn * (y - fitted(nu, off))[:, None]

        p0 = min(max(float(np.mean(y)), 1e-3), 1 - 1e-3)
        start = np.concatenate([[float(qlogis(p0)) - float(np.mean(off))], np.zeros(x.shape[1])])
        nu = _solve_moment(lambda v: score(v, off), start)
    else:
        levels = np.unique(y)
        k_cat = levels.size
        y_idx = np.searchsorted(levels, y) + 1
        px = x.shape[1]

        def fitted(nu: FloatArray, off: FloatArray) -> FloatArray:
            th = nu[: k_cat - 1]
            eta = off + (x @ nu[k_cat - 1 : k_cat - 1 + px])[:, None]
            return np.column_stack([np.mean(_expit(th[k] - eta), axis=1) for k in range(k_cat - 1)])

        ind = np.column_stack([(y_idx <= k + 1).astype(np.float64) for k in range(k_cat - 1)])

        def score(nu: FloatArray, off: FloatArray) -> FloatArray:
            r = ind - fitted(nu, off)
            return np.column_stack([r, -x * np.sum(r, axis=1)[:, None]])

        cut0 = extra.get("cutpoints") if extra.get("engine") == "integrated_ordinal" else None
        if cut0 is None or np.asarray(cut0).size != k_cat - 1:
            counts = np.cumsum(np.bincount(y_idx, minlength=k_cat + 1)[1:])[: k_cat - 1]
            cut0 = qlogis(counts / n)
        start = np.concatenate(
            [np.asarray(cut0, dtype=np.float64) + float(np.mean(off)), np.zeros(px)]
        )
        start = np.where(np.isfinite(start), start, 0.0)
        nu = _solve_moment(lambda v: score(v, off), start)
        cutpoints = nu[: k_cat - 1].copy()
    s = score(nu, off)
    q = nu.size
    h = np.zeros((q, q))
    for col in range(q):
        step = 1e-5 * max(1.0, abs(nu[col]))
        nu_p = nu.copy()
        nu_p[col] = nu[col] + step
        nu_m = nu.copy()
        nu_m[col] = nu[col] - step
        h[:, col] = -(np.sum(score(nu_p, off), axis=0) - np.sum(score(nu_m, off), axis=0)) / (
            2 * step
        )
    h = (h + h.T) / 2.0
    c = np.zeros((q, bt.size))
    for col in range(bt.size):
        step = 1e-5 * max(1.0, abs(bt[col]))
        if offset.direction is not None:
            dvec = offset.direction(bt, col)
            off_p = off + step * dvec
            off_m = off - step * dvec
        else:
            bt_p = bt.copy()
            bt_p[col] = bt[col] + step
            bt_m = bt.copy()
            bt_m[col] = bt[col] - step
            off_p = offset.value(bt_p)
            off_m = offset.value(bt_m)
        c[:, col] = (np.sum(score(nu, off_p), axis=0) - np.sum(score(nu, off_m), axis=0)) / (
            2 * step
        )
    return {
        "nu": nu,
        "score": s,
        "H": h,
        "C": c,
        "cutpoints": cutpoints,
        "fitted": fitted(nu, off),
    }


def _check_nuisance(family: str, y: FloatArray, nuis: dict[str, Any], tol: float = 1e-4) -> None:
    f = nuis["fitted"]
    if f is None or not np.all(np.isfinite(f)):
        raise RuntimeError(
            "The intercept and covariate block of the effect estimates returned non-finite "
            "fitted means."
        )
    if family == "ordinal":
        levels = np.unique(y)
        y_idx = np.searchsorted(levels, y) + 1
        target = np.array([np.mean(y_idx <= k) for k in range(1, levels.size)])
        gap = float(np.max(np.abs(np.mean(f, axis=0) - target)))
        scale = 1.0
    else:
        target = float(np.mean(y))
        gap = abs(float(np.mean(f)) - target)
        scale = max(1.0, abs(target))
    if not math.isfinite(gap) or gap > tol * scale:
        raise RuntimeError(
            "The intercept and covariate block of the effect estimates did not converge: the "
            f"fitted mean differs from the outcome mean by {gap:.3g}."
        )


@dataclass
class _Model:
    family: str
    n: int
    x: FloatArray
    z1: float
    z0: float
    taxa: list[_Taxon]
    taxa_j: list[int]
    excluded: list[int]
    idx_beta: NDArray[np.intp]
    idx_z: int
    idx_nu: NDArray[np.intp]
    p: int
    theta_z: float
    nu: FloatArray
    nuisance: dict[str, Any]
    cutpoints: FloatArray | None
    idx_cut: NDArray[np.intp] | None
    idx_x: NDArray[np.intp]
    reported: NDArray[np.bool_]
    closed_ok: bool
    debiased_bg: NDArray[np.bool_]
    keep_rows: NDArray[np.intp]
    d_full: FloatArray
    s_hat: FloatArray
    col_scale: FloatArray
    parameters: dict[str, Any]
    f1: FloatArray = None  # type: ignore[assignment]
    f0: FloatArray = None  # type: ignore[assignment]
    draws_b: int = 0


def _fixed_part(model: _Model, zv: float) -> FloatArray:
    nu = model.nu
    if model.family == "ordinal":
        assert model.cutpoints is not None
        theta_x = nu[model.cutpoints.size :]
        return model.x @ theta_x + model.theta_z * zv
    return nu[0] + model.x @ nu[1:] + model.theta_z * zv


def _build_model(
    result: Any, contrast: tuple[float, float], degenerate_ratio: float = 0.01
) -> _Model:
    data = result.data
    family = _FAMILY[result.outcome_type]
    step2 = result.step2
    bundle = result.bundle
    extra = step2.extra
    keep = step2.analysis_keep
    if keep is None or keep.size == 0:
        keep = np.ones(bundle.y.size, dtype=bool)
    rows = np.flatnonzero(keep)
    n = rows.size
    x = np.asarray(data.covariates, dtype=np.float64)[rows]
    z = np.asarray(data.exposure, dtype=np.float64)[rows]
    y = np.asarray(data.response, dtype=np.float64)[rows]
    pm = int(bundle.taxa.size)
    if pm == 0:
        raise ValueError("The tested family is empty.")
    m_raw = np.asarray(bundle.m, dtype=np.float64)[rows]
    col_scale = np.asarray(step2.column_scale, dtype=np.float64)
    col_center = np.asarray(step2.column_center, dtype=np.float64)
    m_std = (m_raw - col_center[None, :]) / col_scale[None, :]
    posterior = bundle.posterior.rows(rows).copy()
    posterior.available[np.asarray(step2.degenerate, dtype=bool)] = False

    tab = result.table
    beta_std = np.asarray(tab["estimate"], dtype=np.float64).copy()
    beta_source = np.array(["debiased"] * pm, dtype=object)
    pd_ = bundle.d.shape[1]
    anchor_std = np.asarray(step2.initial_beta, dtype=np.float64)[pd_ : pd_ + pm].copy()
    anchor_std[~np.isfinite(anchor_std)] = 0.0
    bad = ~np.isfinite(beta_std)
    beta_std[bad] = anchor_std[bad]
    beta_source[bad] = "anchor"
    beta_std[~np.isfinite(beta_std)] = 0.0
    beta_raw = beta_std / col_scale
    anchor_raw = anchor_std / col_scale
    reported_flags = np.asarray(tab["reported"], dtype=bool)
    tab_j = np.asarray(tab["j"], dtype=np.intp)
    reported_tax = np.array([bool(np.any(reported_flags[tab_j == j])) for j in bundle.taxa])
    debiased_bg = reported_tax
    bg_raw = np.where(debiased_bg, beta_raw, anchor_raw)
    beta_source[~debiased_bg] = "anchor_background"
    direct: DirectEffect = result.direct
    theta_z = float(direct.table["estimate"])
    theta_source = "debiased"
    if not math.isfinite(theta_z):
        theta_z = float(direct.table["lasso_coef"])
        theta_source = "anchor"
    if not math.isfinite(theta_z):
        theta_z = 0.0
        theta_source = "none"

    taxa_j = sorted(set(int(j) for j in bundle.taxa))
    d_full = data.step1_design()
    s_hat = np.asarray(result.step1.offsets, dtype=np.float64)
    s_hat = s_hat - np.mean(s_hat)
    boxcox = step1_scale(result.step1, data.counts)
    d1 = np.column_stack([np.ones(n), np.full(n, contrast[0]), x])
    d0 = np.column_stack([np.ones(n), np.full(n, contrast[1]), x])
    q = d_full.shape[1]
    z_all = np.asarray(data.exposure, dtype=np.float64)
    taxa: list[_Taxon] = []
    excluded: list[int] = []
    p_count = 0
    parts = np.asarray(bundle.parts)
    for j in taxa_j:
        ft = result.step1.fits[j - 1]
        ok = ft is not None and ft.ok and ft.delta is not None and ft.alpha is not None
        if (
            not ok
            or ft.delta.size != q
            or ft.alpha.size != q
            or not math.isfinite(ft.sigma)
            or ft.sigma <= 0
        ):
            excluded.append(j)
            continue
        ca = np.flatnonzero((bundle.taxa == j) & (parts == "abundance"))
        cp = np.flatnonzero((bundle.taxa == j) & (parts == "prevalence"))
        col_a = int(ca[0]) if ca.size else None
        col_p = int(cp[0]) if cp.size else None
        idx = p_count + np.arange(2 * q + 1)
        p_count += 2 * q + 1
        delta, alpha, sigma = ft.delta, ft.alpha, float(ft.sigma)
        exposure_model = "two_part"
        oj = np.asarray(data.counts[:, j - 1], dtype=np.float64)
        transformed = None if boxcox is None else boxcox.taxon(j - 1)
        ridge = _ridge_fit(delta, alpha, sigma, d_full, s_hat, oj, z_all, transformed=transformed)
        if ridge is not None:
            delta, alpha, sigma = ridge
            exposure_model = "hurdle"
        taxa.append(
            _Taxon(
                j=j,
                exposure_model=exposure_model,
                beta_a=0.0 if col_a is None else float(bg_raw[col_a]),
                beta_p=0.0 if col_p is None else float(bg_raw[col_p]),
                own_a=0.0 if col_a is None else float(beta_raw[col_a]),
                own_p=0.0 if col_p is None else float(beta_raw[col_p]),
                debiased_bg=(col_a is None or bool(debiased_bg[col_a]))
                and (col_p is None or bool(debiased_bg[col_p])),
                col_a=col_a,
                col_p=col_p,
                pi1=_expit(d1 @ delta),
                pi0=_expit(d0 @ delta),
                mu1=d1 @ alpha,
                mu0=d0 @ alpha,
                d1=d1,
                d0=d0,
                sigma=sigma,
                idx_delta=idx[:q],
                idx_alpha=idx[q : 2 * q],
                idx_logsigma=int(idx[2 * q]),
                theta=np.concatenate([delta, alpha, [math.log(sigma)]]),
                oj=oj,
                rj=(oj > 0).astype(np.float64),
                transformed=transformed,
            )
        )
    draw_sd = np.full(pm, np.nan)
    for tx in taxa:
        pi_ = np.concatenate([tx.pi1, tx.pi0])
        mu_ = np.concatenate([tx.mu1, tx.mu0])
        if tx.col_p is not None:
            pbar = float(np.mean(pi_))
            draw_sd[tx.col_p] = math.sqrt(max(pbar * (1 - pbar), 0.0))
        if tx.col_a is not None:
            m1 = float(np.mean(pi_ * mu_))
            m2 = float(np.mean(pi_ * (tx.sigma**2 + mu_**2)))
            draw_sd[tx.col_a] = math.sqrt(max(m2 - m1**2, 0.0))
    with np.errstate(invalid="ignore"):
        degenerate = np.isfinite(draw_sd) & (draw_sd > 0) & (col_scale < degenerate_ratio * draw_sd)
    if step2.degenerate is not None and step2.degenerate.size == pm:
        degenerate = degenerate | np.asarray(step2.degenerate, dtype=bool)
    if np.any(degenerate):
        beta_raw[degenerate] = 0.0
        anchor_raw[degenerate] = 0.0
        bg_raw[degenerate] = 0.0
        beta_source[degenerate] = "degenerate_column"
        for tx in taxa:
            if tx.col_a is not None and degenerate[tx.col_a]:
                tx.beta_a = 0.0
                tx.own_a = 0.0
            if tx.col_p is not None and degenerate[tx.col_p]:
                tx.beta_p = 0.0
                tx.own_p = 0.0

    idx_beta = p_count + np.arange(pm)
    p_count += pm
    idx_z = p_count
    p_count += 1
    offset = _offset(family, extra, m_raw, m_std, posterior, col_scale, col_center, z)
    nuis = _nuisance(family, y, x, offset, np.concatenate([bg_raw, [theta_z]]), extra)
    _check_nuisance(family, y, nuis)
    q_nu = nuis["nu"].size
    idx_nu = p_count + np.arange(q_nu)
    p_count += q_nu
    ordinal = family == "ordinal"
    n_cutpoints = nuis["cutpoints"].size if ordinal else 0
    reported = np.array([bool(np.any(reported_flags[tab_j == j])) for j in taxa_j])
    parameters = {
        "beta_raw": beta_raw,
        "beta_std": beta_std,
        "background_raw": bg_raw,
        "anchor_raw": anchor_raw,
        "beta_source": beta_source,
        "theta_Z": theta_z,
        "theta_source": theta_source,
        "nuisance": nuis["nu"],
        "fitted": nuis["fitted"],
        "degenerate": np.flatnonzero(degenerate) + 1,
        "column": Table(
            {
                "j": bundle.taxa,
                "part": parts,
                "scale": col_scale,
                "center": col_center,
                "draw_sd": draw_sd,
                "degenerate": degenerate,
            }
        ),
    }
    model = _Model(
        family=family,
        n=n,
        x=x,
        z1=float(contrast[0]),
        z0=float(contrast[1]),
        taxa=taxa,
        taxa_j=taxa_j,
        excluded=excluded,
        idx_beta=idx_beta,
        idx_z=idx_z,
        idx_nu=idx_nu,
        p=p_count,
        theta_z=theta_z,
        nu=nuis["nu"],
        nuisance=nuis,
        cutpoints=nuis["cutpoints"] if ordinal else None,
        idx_cut=idx_nu[:n_cutpoints] if ordinal else None,
        idx_x=idx_nu[n_cutpoints:] if ordinal else idx_nu[1:],
        reported=reported,
        closed_ok=family == "gaussian",
        debiased_bg=debiased_bg,
        keep_rows=rows,
        d_full=d_full,
        s_hat=s_hat,
        col_scale=col_scale,
        parameters=parameters,
    )
    model.f1 = _fixed_part(model, contrast[0])
    model.f0 = _fixed_part(model, contrast[1])
    return model


def _attach_draws(model: _Model, b: int, seed: int) -> None:
    stream = rcompat.RUniformStream(int(seed))
    n = model.n
    for tx in model.taxa:
        u = stream.uniform(n * b).reshape(b, n).T
        e = stream.normal(n * b).reshape(b, n).T
        u1 = (u < tx.pi1[:, None]).astype(np.float64)
        u0 = (u < tx.pi0[:, None]).astype(np.float64)
        h1 = tx.mu1[:, None] + tx.sigma * e
        h0 = tx.mu0[:, None] + tx.sigma * e
        c1 = tx.beta_a * h1 + tx.beta_p
        c0 = tx.beta_a * h0 + tx.beta_p
        tx.draws = {
            "U1": u1,
            "U0": u0,
            "h1": h1,
            "h0": h0,
            "e": e,
            "c1": c1,
            "c0": c0,
            "C11": u1 * c1,
            "C00": u0 * c0,
            "C10": u1 * c0,
            "s1": 1.0 - 2.0 * u1,
            "s0": 1.0 - 2.0 * u0,
        }
    model.draws_b = b


def _link(family: str, cutpoints: FloatArray | None) -> tuple[int, Any, Any]:
    if family == "gaussian":
        return 1, (lambda lp, k: lp), (lambda lp, k: np.ones_like(lp))
    if family == "binary":
        return 1, (lambda lp, k: _expit(lp)), (lambda lp, k: _dexpit(lp))
    if family == "count":

        def ginv(lp: FloatArray, k: int) -> FloatArray:
            return np.exp(np.minimum(lp, 30.0))

        def gprime(lp: FloatArray, k: int) -> FloatArray:
            return np.exp(np.minimum(lp, 30.0)) * (lp < 30)

        return 1, ginv, gprime
    assert cutpoints is not None
    return (
        cutpoints.size,
        (lambda lp, k: _expit(cutpoints[k] - lp)),
        (lambda lp, k: -_dexpit(cutpoints[k] - lp)),
    )


def _config_mc(
    model: _Model,
    zu: list[int],
    zh: list[int],
    zf: int,
    want_grad: bool,
    link: tuple[int, Any, Any],
    own_t: int = -1,
) -> tuple[FloatArray, FloatArray | None]:
    n = model.n
    fz = model.f1 if zf == 1 else model.f0
    zval = model.z1 if zf == 1 else model.z0
    lp = np.repeat(fz[:, None], model.draws_b, axis=1)
    own: dict[str, FloatArray] | None = None
    if own_t >= 0:
        tx = model.taxa[own_t]
        dr = tx.draws
        assert dr is not None
        c1 = tx.own_a * dr["h1"] + tx.own_p
        c0 = tx.own_a * dr["h0"] + tx.own_p
        own = {"c1": c1, "c0": c0, "C11": dr["U1"] * c1, "C00": dr["U0"] * c0, "C10": dr["U1"] * c0}
    for t, tx in enumerate(model.taxa):
        src = own if t == own_t else tx.draws
        assert src is not None
        if zu[t] == 1:
            lp = lp + (src["C11"] if zh[t] == 1 else src["C10"])
        else:
            lp = lp + src["C00"]
    n_cut, ginv, gprime = link
    val = np.zeros(n_cut)
    grad = np.zeros((n_cut, model.p)) if want_grad else None
    for k in range(n_cut):
        g = ginv(lp, k)
        val[k] = float(np.mean(g))
        if not want_grad:
            continue
        assert grad is not None
        gp = gprime(lp, k)
        gp_row = np.mean(gp, axis=1)
        grad[k, model.idx_z] = float(np.mean(gp_row)) * zval
        if model.family == "ordinal":
            assert model.cutpoints is not None and model.idx_cut is not None
            grad[k, model.idx_cut[k]] = float(np.mean(_dexpit(model.cutpoints[k] - lp)))
        else:
            grad[k, model.idx_nu[0]] = float(np.mean(gp_row))
        grad[k, model.idx_x] = np.sum(model.x * gp_row[:, None], axis=0) / n
        for t, tx in enumerate(model.taxa):
            dr = tx.draws
            assert dr is not None
            is_own = t == own_t
            b_a = tx.own_a if is_own else tx.beta_a
            u = dr["U1"] if zu[t] == 1 else dr["U0"]
            gpu = gp * u
            if is_own or tx.debiased_bg:
                if tx.col_a is not None:
                    h = dr["h1"] if zh[t] == 1 else dr["h0"]
                    grad[k, model.idx_beta[tx.col_a]] = float(np.mean(gpu * h))
                if tx.col_p is not None:
                    grad[k, model.idx_beta[tx.col_p]] = float(np.mean(gpu))
            d_u = tx.d1 if zu[t] == 1 else tx.d0
            pi = tx.pi1 if zu[t] == 1 else tx.pi0
            if b_a != 0:
                d_h = tx.d1 if zh[t] == 1 else tx.d0
                grad[k, tx.idx_alpha] = (
                    b_a * np.sum(d_h * np.mean(gpu, axis=1)[:, None], axis=0) / n
                )
                grad[k, tx.idx_logsigma] = b_a * tx.sigma * float(np.mean(gpu * dr["e"]))
            sg = dr["s1"] if zu[t] == 1 else dr["s0"]
            if is_own:
                assert own is not None
                cc = own["c1"] if zh[t] == 1 else own["c0"]
            else:
                cc = dr["c1"] if zh[t] == 1 else dr["c0"]
            dif = np.mean(sg * (ginv(lp + sg * cc, k) - g), axis=1)
            grad[k, tx.idx_delta] = np.sum(d_u * (pi * (1 - pi) * dif)[:, None], axis=0) / n
    return val, grad


def _config_closed(
    model: _Model, zu: list[int], zh: list[int], zf: int, want_grad: bool, own_t: int = -1
) -> tuple[FloatArray, FloatArray | None]:
    n = model.n
    fz = model.f1 if zf == 1 else model.f0
    zval = model.z1 if zf == 1 else model.z0
    val = float(np.mean(fz))
    grad = np.zeros((1, model.p)) if want_grad else None
    if grad is not None:
        grad[0, model.idx_z] = zval
        grad[0, model.idx_nu[0]] = 1.0
        grad[0, model.idx_x] = np.mean(model.x, axis=0) if model.x.shape[1] else np.zeros(0)
    for t, tx in enumerate(model.taxa):
        is_own = t == own_t
        b_a = tx.own_a if is_own else tx.beta_a
        b_p = tx.own_p if is_own else tx.beta_p
        pi = tx.pi1 if zu[t] == 1 else tx.pi0
        mu = tx.mu1 if zh[t] == 1 else tx.mu0
        val = val + float(np.mean(pi * (b_a * mu + b_p)))
        if grad is None:
            continue
        d_h = tx.d1 if zh[t] == 1 else tx.d0
        d_u = tx.d1 if zu[t] == 1 else tx.d0
        if is_own or tx.debiased_bg:
            if tx.col_a is not None:
                grad[0, model.idx_beta[tx.col_a]] = float(np.mean(pi * mu))
            if tx.col_p is not None:
                grad[0, model.idx_beta[tx.col_p]] = float(np.mean(pi))
        grad[0, tx.idx_alpha] = b_a * np.sum(d_h * pi[:, None], axis=0) / n
        grad[0, tx.idx_delta] = (
            np.sum(d_u * (pi * (1 - pi) * (b_a * mu + b_p))[:, None], axis=0) / n
        )
    return np.array([val]), grad


def _evaluate(model: _Model, method: str, want_grad: bool) -> dict[str, Any]:
    link = _link(model.family, model.cutpoints)
    n_cut = link[0]
    n_taxa = len(model.taxa)

    def cfg(zu: list[int], zh: list[int], zf: int, own_t: int = -1) -> tuple[Any, Any]:
        if method == "closed":
            return _config_closed(model, zu, zh, zf, want_grad, own_t)
        return _config_mc(model, zu, zh, zf, want_grad, link, own_t)

    ones = [1] * n_taxa
    zeros = [0] * n_taxa
    all1 = cfg(ones, ones, 1)
    all0_z1 = cfg(zeros, zeros, 1)
    all0_z0 = cfg(zeros, zeros, 0)
    effect: list[str] = []
    js: list[int | None] = []
    cuts: list[int] = []
    est: list[float] = []
    grads: list[FloatArray] = []

    def add(name: str, j: int | None, a: tuple[Any, Any], b: tuple[Any, Any]) -> None:
        for k in range(n_cut):
            effect.append(name)
            js.append(j)
            cuts.append(k + 1)
            est.append(float(a[0][k] - b[0][k]))
            if want_grad:
                grads.append(a[1][k] - b[1][k])

    nie: list[tuple[Any, Any]] = []
    for t, tx in enumerate(model.taxa):
        zu = list(ones)
        zu[t] = 0
        zh = list(ones)
        zh[t] = 0
        own_t = -1 if tx.debiased_bg else t
        ref = cfg(ones, ones, 1, own_t) if own_t >= 0 else all1
        c00 = cfg(zu, zh, 1, own_t)
        c10 = cfg(ones, zh, 1, own_t)
        add("NIE", tx.j, ref, c00)
        add("NIE_a", tx.j, ref, c10)
        add("NIE_p", tx.j, c10, c00)
        nie.append((ref[0] - c00[0], (ref[1] - c00[1]) if want_grad else None))
    add("NDE", None, all0_z1, all0_z0)
    add("TIE", None, all1, all0_z1)
    position = {j: i for i, j in enumerate(model.taxa_j)}
    oie_val = np.zeros(n_cut)
    oie_grad = np.zeros((n_cut, model.p)) if want_grad else None
    for t, tx in enumerate(model.taxa):
        if model.reported[position[tx.j]]:
            oie_val = oie_val + nie[t][0]
            if want_grad:
                oie_grad = oie_grad + nie[t][1]
    zero = (np.zeros(n_cut), np.zeros((n_cut, model.p)) if want_grad else None)
    add("OIE_selected", None, (oie_val, oie_grad), zero)
    return {
        "effect": effect,
        "j": js,
        "cut": cuts,
        "estimate": np.array(est),
        "grad": np.vstack(grads) if want_grad else None,
    }


def _influence(model: _Model, result: Any) -> tuple[FloatArray, list[str]]:
    n = model.n
    out = np.zeros((n, model.p))
    names = [""] * model.p
    step2 = result.step2
    rows = model.keep_rows
    for tx in model.taxa:
        if tx.exposure_model == "hurdle":
            s, h = _hurdle_score(tx.theta, tx.oj, tx.rj, model.d_full, model.s_hat, tx.transformed)
        else:
            lik = (
                TaxonLikelihood(tx.oj, model.d_full, model.s_hat)
                if tx.transformed is None
                else TransformedTaxonLikelihood(tx.oj, model.d_full, model.s_hat, tx.transformed)
            )
            s = lik.score(tx.theta)
            h = lik.hessian(tx.theta)
        hi = _solve_or_ginv(h)
        idx = np.concatenate([tx.idx_delta, tx.idx_alpha, [tx.idx_logsigma]])
        out[:, idx] = (s @ hi)[rows]
        q = tx.idx_delta.size
        labels = [f"delta{i}" for i in range(q)] + [f"alpha{i}" for i in range(q)] + ["logsigma"]
        for i, label in zip(idx, labels):
            names[i] = f"taxon{tx.j}_{label}"
    psi = step2.extra.get("score_effect")
    den = step2.extra.get("score_denominator")
    column = model.parameters["column"]
    se_table = np.asarray(result.table["se"], dtype=np.float64)
    for k in range(model.idx_beta.size):
        names[model.idx_beta[k]] = f"beta_{column['j'][k]}_{column['part'][k]}"
        if psi is None or den is None:
            continue
        if not math.isfinite(den[k]) or abs(den[k]) < 1e-8 or not np.all(np.isfinite(psi[:, k])):
            continue
        v = (psi[:, k] - np.mean(psi[:, k])) / den[k]
        se_rep = se_table[k]
        se_emp = math.sqrt(float(np.sum(v**2)))
        if math.isfinite(se_rep) and se_rep > 0 and se_emp > 0:
            v = v * se_rep / se_emp
        out[:, model.idx_beta[k]] = v / model.col_scale[k]
    names[model.idx_z] = "theta_Z"
    dr: DirectEffect = result.direct
    if dr.influence is not None and dr.influence.size == n:
        out[:, model.idx_z] = dr.influence
    elif (
        dr.score_effect is not None
        and math.isfinite(dr.denominator)
        and abs(dr.denominator) >= 1e-8
    ):
        v = (dr.score_effect - np.mean(dr.score_effect)) / dr.denominator
        se_rep = float(dr.table["se"])
        se_emp = math.sqrt(float(np.sum(v**2)))
        if math.isfinite(se_rep) and se_rep > 0 and se_emp > 0:
            v = v * se_rep / se_emp
        out[:, model.idx_z] = v
    nu = model.nuisance
    hi = _solve_or_ginv(nu["H"])
    bt_idx = np.concatenate([model.idx_beta, [model.idx_z]])
    if_bt = out[:, bt_idx].copy()
    if_bt[:, np.flatnonzero(~model.debiased_bg)] = 0.0
    out[:, model.idx_nu] = (nu["score"] + if_bt @ nu["C"].T) @ hi
    px = model.x.shape[1]
    if model.family == "ordinal":
        assert model.cutpoints is not None
        nu_names = [f"cutpoint{i + 1}" for i in range(model.cutpoints.size)]
    else:
        nu_names = ["a0"]
    nu_names += [f"theta_x{i + 1}" for i in range(px)]
    for i, label in zip(model.idx_nu, nu_names):
        names[i] = label
    return out, names


def effects(
    result: Any,
    contrast: tuple[float, float] = (1, 0),
    level: float = 0.95,
    draws: int = 200,
    seed: int = 1,
) -> EffectsResult:
    """Direct and indirect effect estimates after an AMMA analysis.

    For the exposure contrast ``z1`` versus ``z0`` the function estimates
    the indirect effect through each taxon of the tested family (``NIE``),
    its abundance and presence components (``NIE_a``, ``NIE_p``), the direct
    effect (``NDE``), the total indirect effect (``TIE``) and the indirect
    effect through the reported taxa (``OIE_selected``), on the scale of the
    outcome mean (the mean of a continuous outcome, ``P(Y = 1)`` of a binary
    outcome, ``E(Y)`` of a count outcome, and ``P(Y <= k)`` for every
    category ``k`` but the last of an ordinal outcome).  It is a secondary
    analysis: the tested pairs and the decisions of the result are not
    changed.

    The differences are interpretable as natural direct and indirect effects
    under the assumptions of no unmeasured confounding of the
    exposure-outcome, exposure-mediator and mediator-outcome relations given
    the covariates, cross-world independence, positivity, and independence
    of the mediators of different taxa given the exposure and the
    covariates.  The outcome model uses the de-sparsified coefficient for the
    reported taxa and for the taxon whose own effect is evaluated, the
    penalized coefficient of the Step-2 outcome model for the other taxa of
    the tested family, and the exposure coefficient of the post-lasso refit.
    For the identity link the effects are computed in closed form; otherwise
    by Monte Carlo integration with ``draws`` draws per sample and taxon,
    generated from ``seed`` with the random numbers of R.  Standard errors
    are computed by the delta method from the influence functions of the
    Step-1 and Step-2 estimates, and the intervals are Wald intervals.

    For a taxon with at most one detection in an exposure group whose fitted
    two-part model makes a present taxon undetectable in that group, the
    exposure model is a hurdle model in which the exposure acts through
    presence alone (``exposure_model = "hurdle"``).  For a taxon whose
    abundance exposure coefficient is not estimable, the coefficients of the
    two-part model are determined mainly by the penalty of the Step-1
    likelihood, and its effect estimates are numerically less stable than
    those of other taxa.

    For a result fitted with ``boxcox_lambda > 0``, the exposure models of the
    taxa, their draws and the abundance path are on the Box-Cox scale of the
    abundance part; the effects remain on the scale of the outcome mean.

    Parameters
    ----------
    result : AmmaResult
        A result of :func:`amma.fit` without an adjustment set.
    contrast : tuple of two floats
        The exposure values ``(z1, z0)`` that are compared.
    level : float
        Confidence level of the intervals (0.95).
    draws : int
        Number of Monte Carlo draws per sample and taxon for a nonlinear link
        (200).
    seed : int
        Seed of the Monte Carlo draws (1).

    Returns
    -------
    EffectsResult

    Raises
    ------
    ValueError
        For an invalid argument, a result with an adjustment set, or an empty
        tested family.
    RuntimeError
        When the intercept and covariate block of the mean function cannot be
        solved.
    """
    from .procedure import AmmaResult, _check_level, _check_seed

    if not isinstance(result, AmmaResult):
        raise ValueError("`result` must be an AmmaResult (the value of amma.fit).")
    level = _check_level(level, "level")
    if (
        isinstance(draws, (bool, np.bool_))
        or not isinstance(draws, (int, float, np.integer, np.floating))
        or not math.isfinite(float(draws))
        or float(draws) < 1
    ):
        raise ValueError("`draws` must be one positive integer.")
    seed = _check_seed(seed)
    if result.adjustment is not None:
        raise ValueError(
            "Effect estimates are not available for an analysis with an adjustment set "
            '(adjustment = "pds").'
        )
    try:
        z1, z0 = (float(v) for v in contrast)
    except (TypeError, ValueError) as err:
        raise ValueError("`contrast` must be two finite exposure values (z1, z0).") from err
    if not (math.isfinite(z1) and math.isfinite(z0)):
        raise ValueError("`contrast` must be two finite exposure values (z1, z0).")
    return _effects(result, (z1, z0), level, int(draws), seed)


def _effects(
    result: Any, contrast: tuple[float, float], level: float, draws: int, seed: int
) -> EffectsResult:
    model = _build_model(result, contrast)
    method = "closed" if model.closed_ok else "mc"
    b_total: int | None = None
    if method == "mc":
        chunk = 200
        b_total = max(1, int(draws))
        sizes = [chunk] * (b_total // chunk)
        if b_total % chunk:
            sizes.append(b_total % chunk)
        ev: dict[str, Any] | None = None
        for ci, size in enumerate(sizes, start=1):
            _attach_draws(model, size, seed + ci - 1)
            ev_c = _evaluate(model, "mc", True)
            w = size / b_total
            if ev is None:
                ev = ev_c
                ev["estimate"] = w * ev_c["estimate"]
                ev["grad"] = w * ev_c["grad"]
            else:
                ev["estimate"] = ev["estimate"] + w * ev_c["estimate"]
                ev["grad"] = ev["grad"] + w * ev_c["grad"]
        for tx in model.taxa:
            tx.draws = None
        assert ev is not None
    else:
        ev = _evaluate(model, "closed", True)
    if_matrix, names = _influence(model, result)
    grad = ev["grad"]
    influence = if_matrix @ grad.T
    se = np.sqrt(np.sum(influence**2, axis=0))
    out_idx = np.concatenate([model.idx_beta, [model.idx_z], model.idx_nu])
    s1_idx = np.setdiff1d(np.arange(model.p), out_idx)
    inf_out = if_matrix[:, out_idx] @ grad[:, out_idx].T
    inf_s1 = if_matrix[:, s1_idx] @ grad[:, s1_idx].T if s1_idx.size else np.zeros_like(influence)
    estimate = np.asarray(ev["estimate"], dtype=np.float64)
    qn = float(qnorm(np.array([1 - (1 - level) / 2]))[0])
    lower = estimate - qn * se
    upper = estimate + qn * se
    js = ev["j"]
    position = {j: i for i, j in enumerate(model.taxa_j)}
    reported = np.array(
        [None if j is None else bool(model.reported[position[j]]) for j in js], dtype=object
    )
    if model.parameters["theta_source"] == "none":
        nde = np.array([e == "NDE" for e in ev["effect"]])
        for arr in (estimate, se, lower, upper):
            arr[nde] = np.nan
    # The exposure model of a taxon is looked up by the position of the taxon
    # among the taxa of the tested family.
    models = [tx.exposure_model for tx in model.taxa]

    def model_of(j: int) -> str | None:
        i = position[j]
        return models[i] if i < len(models) else None

    names_taxa = result.data.taxon_names
    table = Table(
        {
            "effect": np.array(ev["effect"], dtype=object),
            "taxon": np.array([None if j is None else names_taxa[j - 1] for j in js], dtype=object),
            "j": np.array([np.nan if j is None else j for j in js], dtype=float),
            "cut": np.array(ev["cut"], dtype=int),
            "estimate": estimate,
            "se": se,
            "lower": lower,
            "upper": upper,
            "in_family": np.array([None if j is None else True for j in js], dtype=object),
            "reported": reported,
            "n_reported": np.full(len(js), int(np.sum(model.reported))),
            "exposure_model": np.array(
                [None if j is None else model_of(j) for j in js], dtype=object
            ),
        }
    )
    components = {
        "influence_outcome": inf_out,
        "influence_step1": inf_s1,
        "se_outcome": np.sqrt(np.sum(inf_out**2, axis=0)),
        "se_step1": np.sqrt(np.sum(inf_s1**2, axis=0)),
        "parameter_influence": if_matrix,
        "parameter_names": names,
        "gradient": grad,
    }
    return EffectsResult(
        effects=table,
        influence=influence,
        direct=dict(result.direct.table),
        parameters=model.parameters,
        components=components,
        method=method,
        level=level,
        contrast=contrast,
        draws=b_total,
        seed=seed,
        excluded_taxa=list(model.excluded),
    )
