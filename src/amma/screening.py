"""Exposure-side statistics, their null scale, and the tested family.

The exposure-side statistic of a (taxon, part) pair is the signed normal score
of a likelihood-ratio P value: the penalized Step-1 likelihood-ratio test with
the F reference distribution for the abundance part, and the likelihood-ratio
test of the detection regression for the prevalence part, for which the score
equals the signed root of the statistic.  A taxon whose abundance exposure
coefficient is not estimable has no abundance statistic.  The tested family is
the ``k`` pairs with the largest absolute statistic within each part, and the
exposure-side P value of a tested pair is conditional on its retention.

This module corresponds to the first section of ``amma_procedure.R`` of the R
package AMMA.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._rmath import (
    DBL_XMIN,
    dnorm,
    dnorm_log,
    p_adjust_bh,
    pnorm,
    r_mad0,
    r_median,
    r_quantile,
    r_var,
    signed_z_from_two_sided_p,
)
from .step1 import Step1Fit, shift_mixture_fit

FloatArray = NDArray[np.float64]

PARTS = ("abundance", "prevalence")
#: Bound of the null center of the latent-presence statistic.
LATENT_CENTER_BOUND = 1.5


@dataclass
class ExposureStatistics:
    """Exposure-side statistics of every taxon.

    Attributes
    ----------
    j : ndarray of int
        One-based taxon indices.
    abundance, prevalence : ndarray
        Signed normal scores of the likelihood-ratio P values; ``NaN`` for a
        taxon that Step 1 did not fit and, in the abundance part, for a taxon
        whose abundance exposure coefficient is not estimable.
    ok : ndarray of bool
        Whether Step 1 fitted the taxon.
    prevalence_calibration : dict or None
        Null center and width of the latent-presence statistic, when that
        statistic is used.
    """

    j: NDArray[np.intp]
    abundance: FloatArray
    prevalence: FloatArray
    ok: NDArray[np.bool_]
    prevalence_calibration: dict[str, Any] | None = None


def exposure_statistics(
    step1: Step1Fit, prevalence_statistic: str = "detection"
) -> ExposureStatistics:
    """Signed normal scores of the likelihood-ratio P values of the two parts.

    The score of a pair is the upper-tail standard normal quantile of
    ``p / 2`` with the sign of the estimated exposure coefficient, where the P
    value ``p`` is bounded below by ``1e-300``.  A missing P value gives a
    missing statistic.

    Parameters
    ----------
    step1 : Step1Fit
        The Step-1 fit.
    prevalence_statistic : {"detection", "latent"}
        ``"detection"`` uses the likelihood-ratio test of the detection
        regression.  ``"latent"`` uses the likelihood-ratio test of the
        exposure coefficient of the presence part of the Step-1 model, centered
        at the null center of a two-group mixture of the statistics.
    """
    tab = step1.table
    ok = tab["ok"].astype(bool)
    abund = np.where(ok, signed_z_from_two_sided_p(tab["p_a1"], tab["a1_hat"]), np.nan)
    calibration = None
    if prevalence_statistic == "latent":
        p_lat = np.where(
            np.isfinite(tab["p_delta1_lrt"]), tab["p_delta1_lrt"], tab["p_delta1_wald"]
        )
        t_lat = np.where(ok, signed_z_from_two_sided_p(p_lat, tab["delta1_hat"]), np.nan)
        fin = np.isfinite(t_lat)
        mx = shift_mixture_fit(t_lat[fin], np.ones(int(np.sum(fin))), LATENT_CENTER_BOUND)
        center = mx["center"] if math.isfinite(mx["center"]) else 0.0
        width = math.sqrt(1.0 + mx["w0"] ** 2) if math.isfinite(mx["w0"]) else 1.0
        calibration = {
            "statistic": "latent",
            "center": center,
            "width": width,
            "K": mx["K"],
            "pi0": mx["pi0"],
            "n": mx["n"],
            "bound": LATENT_CENTER_BOUND,
            "clipped": bool(mx["clipped"]),
        }
        prev = t_lat - center
    else:
        prev = np.where(
            ok, signed_z_from_two_sided_p(tab["p_prev_obs"], tab["delta1_obs_hat"]), np.nan
        )
    return ExposureStatistics(tab["j"].astype(np.intp), abund, prev, ok, calibration)


def null_scale_mixture(t: FloatArray) -> dict[str, Any]:
    """Null width of the zero-centered two-group mixture of the statistics of one part.

    The model is ``t_j ~ pi_0 N(0, w0^2) + sum_{k=1}^K pi_k N(mu_k, w0^2 +
    tau_k^2)`` with ``K`` in {0, 1, 2} selected by ``-2 l + (1 + 3 K) log m``.
    Fewer than ten statistics give ``w0 = 1``.

    Returns
    -------
    dict
        ``w0``, ``K``, ``pi0`` and ``n``.
    """
    t = np.asarray(t, dtype=np.float64)
    t = t[np.isfinite(t)]
    m = t.size
    if m < 10:
        return {"w0": 1.0, "K": None, "pi0": float("nan"), "n": m}

    def loglik(k: int, w0: float, pi: FloatArray, mu: FloatArray, tau2: FloatArray) -> float:
        with np.errstate(invalid="ignore", divide="ignore"):
            dens = pi[0] * dnorm(t, 0.0, w0)
            for c in range(k):
                dens = dens + pi[c + 1] * dnorm(t, mu[c], math.sqrt(w0**2 + tau2[c]))
            dens = np.where(dens <= 0, DBL_XMIN, dens)
            return float(np.sum(np.log(dens)))

    def em(
        k: int, w0: float, pi: FloatArray, mu: FloatArray, tau2: FloatArray
    ) -> tuple[float, float, FloatArray] | None:
        pi, mu, tau2 = pi.copy(), mu.copy(), tau2.copy()
        ll = loglik(k, w0, pi, mu, tau2)
        with np.errstate(invalid="ignore", divide="ignore"):
            for _ in range(500):
                comp = np.zeros((m, k + 1))
                comp[:, 0] = pi[0] * dnorm(t, 0.0, w0)
                for c in range(k):
                    comp[:, c + 1] = pi[c + 1] * dnorm(t, mu[c], np.sqrt(w0**2 + tau2[c]))
                tot = np.sum(comp, axis=1)
                tot = np.where(tot <= 0, DBL_XMIN, tot)
                r = comp / tot[:, None]
                rbar = np.maximum(np.mean(r, axis=0), 1e-8)
                pi = rbar / np.sum(rbar)
                w0 = float(np.sqrt(np.maximum(np.sum(r[:, 0] * t**2) / np.sum(r[:, 0]), 0.05)))
                for c in range(k):
                    mu[c] = np.sum(r[:, c + 1] * t) / np.sum(r[:, c + 1])
                    tau2[c] = np.maximum(
                        np.sum(r[:, c + 1] * (t - mu[c]) ** 2) / np.sum(r[:, c + 1]) - w0**2, 1e-8
                    )
                ll_new = loglik(k, w0, pi, mu, tau2)
                if not math.isfinite(ll_new):
                    ll = ll_new
                    break
                if math.isnan(ll):
                    return None
                if abs(ll_new - ll) < 1e-8 * (1.0 + abs(ll_new)):
                    ll = ll_new
                    break
                ll = ll_new
        return ll, w0, pi

    w0_0 = math.sqrt(float(np.mean(t**2)))
    fits: list[tuple[int, float, float, float]] = [
        (0, float(np.sum(dnorm_log(t, 0.0, w0_0))), w0_0, 1.0)
    ]
    far = t[np.abs(t) > 2]
    if far.size < 2:
        far = t
    tau2_0 = max(r_var(t) - 1.0, 1.0)
    for k in (1, 2):
        probs = (np.arange(1, k + 1) - 0.5) / k
        mu_sets = [
            r_quantile(far, probs),
            r_quantile(t, probs),
            np.array([r_median(far)]) if k == 1 else np.array([np.min(far), np.max(far)]),
        ]
        best: tuple[float, float, FloatArray] | None = None
        for mu_start in dict.fromkeys(map(tuple, mu_sets)):
            for w0 in (1.0, 1.5):
                f = em(
                    k,
                    w0,
                    np.concatenate([[0.5], np.full(k, 0.5 / k)]),
                    np.array(mu_start, dtype=np.float64),
                    np.full(k, tau2_0),
                )
                if f is None or not math.isfinite(f[0]) or f[2][0] < 0.05:
                    continue
                if best is None or f[0] > best[0]:
                    best = f
        if best is not None:
            fits.append((k, best[0], best[1], float(best[2][0])))
    bic = [-2.0 * ll + (1 + 3 * k) * math.log(m) for k, ll, _, _ in fits]
    k_sel, _, w0_sel, pi0_sel = fits[int(np.argmin(bic))]
    return {"w0": w0_sel, "K": k_sel, "pi0": pi0_sel, "n": m}


@dataclass
class ExposureReference:
    """Exposure-side statistics with the null scale of each part.

    Attributes
    ----------
    statistics : ExposureStatistics
        The statistics.
    scale : dict
        Null scale per part.
    rule : dict
        Description of the rule that set the scale of each part.
    mixture : dict
        The fitted mixture per part, when one was used.
    null_scale : str
        The requested rule, ``"mixture"`` or ``"mad"``.
    """

    statistics: ExposureStatistics
    scale: dict[str, float]
    rule: dict[str, str]
    mixture: dict[str, dict[str, Any] | None]
    null_scale: str

    def scaled(self, part: str) -> FloatArray:
        """Statistics of ``part`` divided by its null scale."""
        values: FloatArray = getattr(self.statistics, part)
        return values / self.scale[part]


def exposure_reference(
    step1: Step1Fit, null_scale: str = "mixture", prevalence_statistic: str = "detection"
) -> ExposureReference:
    """Null scale of the exposure-side statistic of each part.

    With ``null_scale="mixture"`` the scale of the abundance part is
    ``max(1, w0)``, with ``w0`` the null width of :func:`null_scale_mixture`;
    otherwise, and always for the prevalence part under the detection
    statistic, it is the median absolute deviation from zero.  Under the
    latent-presence statistic the scale of the prevalence part is the maximum
    of one and the fitted null width.
    """
    ez = exposure_statistics(step1, prevalence_statistic)
    scale: dict[str, float] = {}
    rule = {part: "mad(T, center = 0)" for part in PARTS}
    mixture: dict[str, dict[str, Any] | None] = {part: None for part in PARTS}
    for part in PARTS:
        v = getattr(ez, part)
        v = v[np.isfinite(v)]
        if part == "prevalence" and ez.prevalence_calibration is not None:
            mixture[part] = ez.prevalence_calibration
            rule[part] = (
                "latent-presence likelihood-ratio root, free-center mixture: width sqrt(1 + w0^2)"
            )
            scale[part] = max(1.0, ez.prevalence_calibration["width"])
            continue
        if null_scale == "mixture" and part == "abundance":
            mx = null_scale_mixture(v)
            mixture[part] = mx
            rule[part] = "max(1, w0) of the zero-centered mixture after the shift correction"
            scale[part] = max(1.0, mx["w0"])
            continue
        s = r_mad0(v) if v.size else float("nan")
        scale[part] = 1.0 if (not math.isfinite(s) or s <= 0) else s
    return ExposureReference(ez, scale, rule, mixture, null_scale)


def _size_rule(z: FloatArray, level: float, kmin: int, kmax: int) -> int:
    p = 2.0 * pnorm(-np.abs(z))
    count = int(np.sum(p_adjust_bh(p) <= level))
    k = max(int(kmin), min(int(kmax), count))
    return int(max(0, min(k, z.size - 1)))


def adaptive_k(
    ref: ExposureReference, level: float = 0.5, kmin: int = 8, kmax: int = 64
) -> dict[str, int]:
    """Size of the tested family of each part.

    The size is the number of pairs whose marginal exposure-side P value on
    the null scale of the part has a Benjamini-Hochberg adjusted value at most
    ``level``, bounded to ``[kmin, kmax]`` and to one less than the number of
    finite statistics.
    """
    out: dict[str, int] = {}
    for part in PARTS:
        z = ref.scaled(part)
        z = z[np.isfinite(z)]
        out[part] = _size_rule(z, level, kmin, kmax) if z.size else 0
    return out


def adaptive_cutoff(
    ref: ExposureReference,
    k: dict[str, int],
    level: float = 0.5,
    kmin: int = 8,
    kmax: int = 64,
    iterations: int = 60,
) -> dict[str, dict[int, float]]:
    """Retention threshold of each retained pair under the adaptive size.

    For a retained pair, the threshold is the smallest absolute value of its
    scaled statistic at which it is still retained given the other statistics
    of the part, found by bisection on the retention rule.

    Returns
    -------
    dict
        Per part, a dictionary from the one-based taxon index to the threshold.
    """
    out: dict[str, dict[int, float]] = {}
    for part in PARTS:
        z_all = ref.scaled(part)
        ok = np.flatnonzero(np.isfinite(z_all))
        z = z_all[ok]
        kk = int(k[part])
        thresholds: dict[int, float] = {}
        if z.size and kk > 0 and z.size > kk:
            az = np.abs(z)
            sel = np.argsort(-az, kind="stable")[:kk]
            for i in sel:
                others = np.delete(az, i)
                lo = 0.0
                hi = float(az[i])
                for _ in range(iterations):
                    mid = (lo + hi) / 2.0
                    zz = az.copy()
                    zz[i] = mid
                    rank_i = 1 + int(np.sum(others > mid))
                    if rank_i <= _size_rule(zz, level, kmin, kmax):
                        hi = mid
                    else:
                        lo = mid
                thresholds[int(ref.statistics.j[ok][i])] = hi
        out[part] = thresholds
    return out


def screen_family(ref: ExposureReference, k: dict[str, int]) -> dict[str, NDArray[np.intp]]:
    """The tested family: the ``k`` largest absolute statistics of each part.

    Returns
    -------
    dict
        Per part, the sorted one-based indices of the tested taxa.
    """
    out: dict[str, NDArray[np.intp]] = {}
    for part in PARTS:
        z = getattr(ref.statistics, part)
        idx = np.flatnonzero(np.isfinite(z))
        if idx.size == 0:
            out[part] = np.zeros(0, dtype=np.intp)
            continue
        order = np.argsort(-np.abs(z[idx]), kind="stable")[: int(k[part])]
        out[part] = np.sort(ref.statistics.j[idx[order]])
    return out


def exposure_p_values(
    taxa: NDArray[np.intp],
    parts: np.ndarray,
    ref: ExposureReference,
    k: dict[str, int],
    cutoff: dict[str, dict[int, float]] | None = None,
) -> dict[str, FloatArray]:
    """Marginal and retention-conditional exposure-side P values of the tested pairs.

    Conditional on retention, the P value is ``2 Phi(-|t|) / (2 Phi(-c))`` with
    ``t`` the scaled statistic and ``c`` the retention threshold: the
    ``(k + 1)``-th largest absolute scaled statistic of the part, or the own
    threshold of the pair when ``cutoff`` is given.  A part with at most ``k``
    finite statistics retains every pair, and the conditional value is then
    the marginal one.

    Returns
    -------
    dict
        ``exposure_p_marginal``, ``exposure_p_conditional``, ``exposure_scale``
        and ``exposure_cutoff``, one value per tested pair.
    """
    m = taxa.size
    marg = np.full(m, np.nan)
    cond = np.full(m, np.nan)
    cut_used = np.full(m, np.nan)
    scale_used = np.full(m, np.nan)
    position = {int(j): i for i, j in enumerate(ref.statistics.j)}
    for part in PARTS:
        sel = np.flatnonzero(parts == part)
        if sel.size == 0:
            continue
        kk = int(k[part])
        z_all = ref.scaled(part)
        z_sel = z_all[[position[int(j)] for j in taxa[sel]]]
        marg[sel] = 2.0 * pnorm(-np.abs(z_sel))
        scale_used[sel] = ref.scale[part]
        za = np.abs(z_all[np.isfinite(z_all)])
        if za.size > kk:
            c_part = np.sort(za)[::-1][kk]
            c_row = np.full(sel.size, c_part)
            if cutoff is not None and cutoff.get(part):
                for pos, j in enumerate(taxa[sel]):
                    own = cutoff[part].get(int(j))
                    if own is not None and not math.isnan(own):
                        c_row[pos] = own
            cut_used[sel] = c_row
            denom = 2.0 * pnorm(-c_row)
            good = np.isfinite(denom) & (denom > 0)
            values = np.full(sel.size, np.nan)
            values[good] = np.minimum(1.0, 2.0 * pnorm(-np.abs(z_sel[good])) / denom[good])
            cond[sel] = values
        else:
            cond[sel] = marg[sel]
    return {
        "exposure_p_marginal": marg,
        "exposure_p_conditional": cond,
        "exposure_scale": scale_used,
        "exposure_cutoff": cut_used,
    }


@dataclass
class Screening:
    """The tested family with its exposure-side quantities.

    Attributes
    ----------
    reference : ExposureReference
        Statistics and null scales.
    k : dict
        Size of the tested family per part.
    k_rule : dict or None
        ``level``, ``min`` and ``max`` of the adaptive size, or ``None`` for a
        fixed size.
    cutoff : dict or None
        Retention thresholds per part under the adaptive size.
    family : dict
        Sorted one-based indices of the tested taxa per part.
    taxa : ndarray of int
        One-based taxon index of every tested pair, the abundance part first.
    parts : ndarray of str
        Part of every tested pair.
    exposure : dict
        Exposure-side P values, scale and threshold of every tested pair
        (see :func:`exposure_p_values`).
    """

    reference: ExposureReference
    k: dict[str, int]
    k_rule: dict[str, Any] | None
    cutoff: dict[str, dict[int, float]] | None
    family: dict[str, NDArray[np.intp]]
    taxa: NDArray[np.intp]
    parts: np.ndarray
    exposure: dict[str, FloatArray]


_K_MESSAGE = (
    '`k` must be "adaptive", one whole number that is at least 1, or a dictionary with the '
    "keys `abundance` and `prevalence` whose values are whole numbers that are at least 1."
)


def normalize_k(k: Any) -> str | dict[str, int]:
    """Validate the size of the tested family.

    Parameters
    ----------
    k : "adaptive", number, or dict
        ``"adaptive"``; one whole number that is at least 1, used in both
        parts; or a dictionary with the keys ``"abundance"`` and
        ``"prevalence"`` whose values are whole numbers that are at least 1,
        one size per part.  A whole number may be an integer or a floating
        point value without a fractional part.

    Returns
    -------
    str or dict
        ``"adaptive"``, or the size of each part as an integer.

    Raises
    ------
    ValueError
        For any other value, including a number with a fractional part and a
        number that is not finite.
    """

    def size(value: Any) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(_K_MESSAGE)
        number = float(value)
        if not math.isfinite(number) or number < 1 or number != round(number):
            raise ValueError(_K_MESSAGE)
        return int(number)

    if isinstance(k, str):
        if k != "adaptive":
            raise ValueError(_K_MESSAGE)
        return k
    if isinstance(k, Mapping):
        if set(k) != set(PARTS):
            raise ValueError(_K_MESSAGE)
        return {part: size(k[part]) for part in PARTS}
    return {part: size(k) for part in PARTS}


def screen(
    step1: Step1Fit,
    k: int | str | Mapping[str, int] = "adaptive",
    null_scale: str = "mixture",
    prevalence_statistic: str = "detection",
    k_level: float = 0.5,
    k_min: int = 8,
    k_max: int = 64,
) -> Screening:
    """Select the tested family and compute its exposure-side P values.

    Parameters
    ----------
    step1 : Step1Fit
        The Step-1 fit.
    k : int, dict or "adaptive"
        Size of the tested family per part: one whole number used in both
        parts, a dictionary with the keys ``"abundance"`` and ``"prevalence"``
        that gives each part its own fixed size, or ``"adaptive"`` for the
        size set from the exposure-side statistics (:func:`adaptive_k`), in
        which case every retained pair uses its own retention threshold
        (:func:`adaptive_cutoff`).
    null_scale : {"mixture", "mad"}
        Rule of the null scale of the abundance part.
    prevalence_statistic : {"detection", "latent"}
        Statistic of the prevalence part.
    k_level, k_min, k_max : float, int, int
        Level and bounds of the adaptive size.

    Returns
    -------
    Screening
    """
    requested = normalize_k(k)
    ref = exposure_reference(step1, null_scale, prevalence_statistic)
    cutoff: dict[str, dict[int, float]] | None = None
    k_rule: dict[str, Any] | None = None
    if isinstance(requested, str):
        k_rule = {"level": k_level, "min": int(k_min), "max": int(k_max)}
        sizes = adaptive_k(ref, k_level, k_min, k_max)
        cutoff = adaptive_cutoff(ref, sizes, k_level, k_min, k_max)
    else:
        sizes = requested
    family = screen_family(ref, sizes)
    taxa = np.concatenate([family["abundance"], family["prevalence"]]).astype(np.intp)
    parts = np.array(
        ["abundance"] * family["abundance"].size + ["prevalence"] * family["prevalence"].size,
        dtype=object,
    )
    exposure = exposure_p_values(taxa, parts, ref, sizes, cutoff)
    return Screening(ref, sizes, k_rule, cutoff, family, taxa, parts, exposure)
