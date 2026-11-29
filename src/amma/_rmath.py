"""Elementary numerical functions with the conventions of R.

Each function reproduces the formula that the corresponding R function
evaluates, so that intermediate quantities agree with the R package AMMA
to floating-point accuracy, including in the tails of the
normal distribution and of the F distribution.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import special

FloatArray = NDArray[np.float64]

DBL_EPSILON = float(np.finfo(np.float64).eps)
DBL_XMIN = float(np.finfo(np.float64).tiny)
_LN_SQRT_2PI = 0.918938533204672741780329736406
_INV_SQRT_2PI = 0.398942280401432677939946059934


def plogis(x: ArrayLike) -> FloatArray:
    """Logistic distribution function, evaluated as ``1 / (1 + exp(-x))``."""
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def qlogis(p: ArrayLike) -> FloatArray:
    """Logistic quantile function, ``log(p / (1 - p))``."""
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(p / (1.0 - p))


def pnorm(x: ArrayLike) -> FloatArray:
    """Standard normal distribution function."""
    return special.ndtr(np.asarray(x, dtype=np.float64))


def pnorm_log(x: ArrayLike) -> FloatArray:
    """Logarithm of the standard normal distribution function."""
    return special.log_ndtr(np.asarray(x, dtype=np.float64))


def dnorm(x: ArrayLike, mean: ArrayLike = 0.0, sd: ArrayLike = 1.0) -> FloatArray:
    """Normal density."""
    x = np.asarray(x, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    z = (x - mean) / sd
    with np.errstate(over="ignore", under="ignore"):
        return _INV_SQRT_2PI * np.exp(-0.5 * z * z) / sd


def dnorm_log(x: ArrayLike, mean: ArrayLike = 0.0, sd: ArrayLike = 1.0) -> FloatArray:
    """Logarithm of the normal density."""
    x = np.asarray(x, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    z = (x - mean) / sd
    return -(_LN_SQRT_2PI + 0.5 * z * z + np.log(sd))


def qnorm_upper(p: ArrayLike) -> FloatArray:
    """Upper-tail standard normal quantile, ``qnorm(p, lower.tail = FALSE)``."""
    return -special.ndtri(np.asarray(p, dtype=np.float64))


def qnorm_from_log(log_p: ArrayLike) -> FloatArray:
    """Standard normal quantile of a lower-tail probability given on the log scale."""
    return special.ndtri_exp(np.asarray(log_p, dtype=np.float64))


def pchisq1_upper(stat: ArrayLike) -> FloatArray:
    """Upper-tail probability of the chi-squared distribution with one degree of freedom."""
    stat = np.asarray(stat, dtype=np.float64)
    return special.erfc(np.sqrt(stat / 2.0))


def pf1_upper(x: ArrayLike, df2: ArrayLike) -> FloatArray:
    """Upper-tail probability of the F distribution with 1 and ``df2`` degrees of freedom.

    The value is ``pf(x, 1, df2, lower.tail = FALSE)`` of R.  The square of a
    variable with the Student t distribution with ``df2`` degrees of freedom
    has the F distribution with 1 and ``df2`` degrees of freedom, so the
    probability is evaluated as ``2 P(T <= -sqrt(x))``.  This form keeps the
    relative accuracy of the probability in the upper tail, which the
    conversion of a small P value to a normal score requires.
    """
    x = np.asarray(x, dtype=np.float64)
    df2 = np.asarray(df2, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        root = np.sqrt(x)
        tail = 2.0 * special.stdtr(df2, -root)
        # For one residual degree of freedom T is Cauchy. Its exact tail
        # avoids loss of precision near x = 0 and cancellation for large x.
        return np.where(df2 == 1, (2.0 / np.pi) * np.arctan2(1.0, root), tail)[()]


def two_sided_normal_p(z: ArrayLike) -> FloatArray:
    """Two-sided normal P value, ``2 * pnorm(-abs(z))``."""
    z = np.asarray(z, dtype=np.float64)
    return 2.0 * special.ndtr(-np.abs(z))


def r_sum(x: ArrayLike) -> float:
    """Sum of the entries of ``x`` with extended-precision accumulation."""
    return math.fsum(np.asarray(x, dtype=np.float64).ravel().tolist())


def r_mean(x: ArrayLike) -> float:
    """Arithmetic mean."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    return float(np.mean(x))


def r_var(x: ArrayLike) -> float:
    """Sample variance with denominator ``n - 1`` (``NaN`` for fewer than two values)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 2:
        return float("nan")
    m = np.mean(x)
    d = x - m
    return float(np.sum(d * d) / (n - 1))


def r_sd(x: ArrayLike) -> float:
    """Sample standard deviation with denominator ``n - 1``."""
    v = r_var(x)
    return float(math.sqrt(v)) if v == v else float("nan")


def r_median(x: ArrayLike) -> float:
    """Sample median."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.size
    if n == 0:
        return float("nan")
    half = (n + 1) // 2
    if n % 2 == 1:
        return float(x[half - 1])
    return float((x[half - 1] + x[half]) / 2.0)


def r_quantile(x: ArrayLike, probs: ArrayLike) -> FloatArray:
    """Sample quantiles by linear interpolation of the order statistics (R type 7)."""
    xs = np.sort(np.asarray(x, dtype=np.float64))
    probs = np.atleast_1d(np.asarray(probs, dtype=np.float64))
    n = xs.size
    index = 1.0 + max(n - 1, 0) * probs
    lo = np.floor(index).astype(int)
    hi = np.ceil(index).astype(int)
    qs = xs[lo - 1].copy()
    upper = xs[hi - 1]
    sel = (index > lo) & (upper != qs)
    h = (index - lo)[sel]
    qs[sel] = (1.0 - h) * qs[sel] + h * upper[sel]
    return qs


def r_mad0(x: ArrayLike) -> float:
    """Median absolute deviation from zero, scaled by 1.4826."""
    return 1.4826 * r_median(np.abs(np.asarray(x, dtype=np.float64)))


def p_adjust_bh(p: ArrayLike) -> FloatArray:
    """Benjamini-Hochberg adjusted P values."""
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    if n == 0:
        return p.copy()
    order = np.argsort(-p, kind="stable")
    ranks = np.arange(n, 0, -1, dtype=np.float64)
    adjusted = np.minimum(1.0, np.minimum.accumulate(n / ranks * p[order]))
    out = np.empty(n, dtype=np.float64)
    out[order] = adjusted
    return out


def signed_z_from_two_sided_p(p: ArrayLike, estimate: ArrayLike) -> FloatArray:
    """Signed normal score of a two-sided P value and the sign of an estimate.

    The P value is bounded to ``[1e-300, 1]`` before the transformation, and a
    missing P value or estimate gives a missing score.
    """
    p = np.asarray(p, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        clipped = np.minimum(np.maximum(p, 1e-300), 1.0)
        z = qnorm_upper(clipped / 2.0)
    z = np.where(np.isfinite(z), z, np.nan)
    return z * np.sign(estimate)


def qnorm(p: ArrayLike) -> FloatArray:
    """Standard normal quantile function by the algorithm of R's ``qnorm``.

    The algorithm is AS 241 of Wichura (1988), with the branches and
    coefficients of R for the lower tail on the probability scale.  The
    result agrees with R for probabilities of at least ``exp(-729)``, which
    includes every value that the normal random numbers of R can take.
    """
    p = np.asarray(p, dtype=np.float64)
    out = np.full(p.shape, np.nan)
    q = p - 0.5
    central = np.abs(q) <= 0.425
    if np.any(central):
        qc = q[central]
        r = 0.180625 - qc * qc
        num = (
            (
                (
                    (
                        (
                            (r * 2509.0809287301226727 + 33430.575583588128105) * r
                            + 67265.770927008700853
                        )
                        * r
                        + 45921.953931549871457
                    )
                    * r
                    + 13731.693765509461125
                )
                * r
                + 1971.5909503065514427
            )
            * r
            + 133.14166789178437745
        ) * r + 3.387132872796366608
        den = (
            (
                (
                    (
                        (
                            (r * 5226.495278852854561 + 28729.085735721942674) * r
                            + 39307.89580009271061
                        )
                        * r
                        + 21213.794301586595867
                    )
                    * r
                    + 5394.1960214247511077
                )
                * r
                + 687.1870074920579083
            )
            * r
            + 42.313330701600911252
        ) * r + 1.0
        out[central] = qc * num / den
    tail = ~central & (p > 0) & (p < 1)
    if np.any(tail):
        qt = q[tail]
        pt = p[tail]
        with np.errstate(divide="ignore"):
            lp = np.log(np.where(qt > 0, (0.5 - pt) + 0.5, pt))
        r = np.sqrt(-lp)
        val = np.empty_like(r)
        near = r <= 5.0
        if np.any(near):
            rn = r[near] - 1.6
            val[near] = (
                (
                    (
                        (
                            (
                                (
                                    (rn * 7.7454501427834140764e-4 + 0.0227238449892691845833) * rn
                                    + 0.24178072517745061177
                                )
                                * rn
                                + 1.27045825245236838258
                            )
                            * rn
                            + 3.64784832476320460504
                        )
                        * rn
                        + 5.7694972214606914055
                    )
                    * rn
                    + 4.6303378461565452959
                )
                * rn
                + 1.42343711074968357734
            ) / (
                (
                    (
                        (
                            (
                                (
                                    (rn * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * rn
                                    + 0.0151986665636164571966
                                )
                                * rn
                                + 0.14810397642748007459
                            )
                            * rn
                            + 0.68976733498510000455
                        )
                        * rn
                        + 1.6763848301838038494
                    )
                    * rn
                    + 2.05319162663775882187
                )
                * rn
                + 1.0
            )
        far = ~near
        if np.any(far):
            rf = r[far]
            huge = rf > 27.0
            rf2 = rf - 5.0
            mid = (
                (
                    (
                        (
                            (
                                (
                                    (rf2 * 2.01033439929228813265e-7 + 2.71155556874348757815e-5)
                                    * rf2
                                    + 0.0012426609473880784386
                                )
                                * rf2
                                + 0.026532189526576123093
                            )
                            * rf2
                            + 0.29656057182850489123
                        )
                        * rf2
                        + 1.7848265399172913358
                    )
                    * rf2
                    + 5.4637849111641143699
                )
                * rf2
                + 6.6579046435011037772
            ) / (
                (
                    (
                        (
                            (
                                (
                                    (rf2 * 2.04426310338993978564e-15 + 1.4215117583164458887e-7)
                                    * rf2
                                    + 1.8463183175100546818e-5
                                )
                                * rf2
                                + 7.868691311456132591e-4
                            )
                            * rf2
                            + 0.0148753612908506148525
                        )
                        * rf2
                        + 0.13692988092273580531
                    )
                    * rf2
                    + 0.59983220655588793769
                )
                * rf2
                + 1.0
            )
            val[far] = np.where(huge, rf * math.sqrt(2.0), mid)
        out[tail] = np.where(qt < 0, -val, val)
    out[p == 0] = -np.inf
    out[p == 1] = np.inf
    return out
