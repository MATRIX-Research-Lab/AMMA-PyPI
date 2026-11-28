"""Lasso and elastic-net regression with the algorithm of the R package glmnet.

The solvers follow the coordinate-descent routines of glmnet for the
gaussian, binomial and Poisson families: the same objective scaling
(observation weights normalized to sum to one), the same standardization of
the columns (variances with denominator ``n``), the same rescaling of the
penalty factors to sum to the number of columns, the same sequence of penalty
values, the same order of the coordinate updates with the same active-set
strategy, and the same convergence rule.  Following the algorithm rather than
only its objective keeps the difference from glmnet at the level of
floating-point error instead of the level of its convergence threshold.

``cv_glmnet`` reproduces ``cv.glmnet`` for a supplied fold assignment: the
path on all observations, one path per fold on its own penalty sequence,
predictions at the penalty values of the full path by linear interpolation of
the coefficients, and the ``lambda.min`` and ``lambda.1se`` rules.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_BIG = 9.9e35
_FDEV = 1e-5
_DEVMAX = 0.999
_EPS = 1e-6
_MNLAM = 5
_PMIN = 1e-9


class GlmnetError(RuntimeError):
    """A condition under which glmnet signals an error."""


@dataclass
class GlmnetFit:
    """A path of penalized fits.

    Attributes
    ----------
    a0 : ndarray, shape (L,)
        Intercepts.
    beta : ndarray, shape (p, L)
        Coefficients on the original scale of the columns.
    lambda_ : ndarray, shape (L,)
        Penalty values, decreasing.
    dev_ratio : ndarray, shape (L,)
        Fraction of the null deviance explained.
    nulldev : float
        Null deviance.
    npasses : int
        Number of passes over the coordinates.
    jerr : int
        Zero, or the negative code of a penalty value at which the iteration
        limit was reached; the fits at larger penalty values are returned.
    family : str
        ``"gaussian"``, ``"binomial"`` or ``"poisson"``.
    """

    a0: FloatArray
    beta: FloatArray
    lambda_: FloatArray
    dev_ratio: FloatArray
    nulldev: float
    npasses: int
    jerr: int
    family: str

    @property
    def empty(self) -> bool:
        """Whether no penalty value was fitted (glmnet then returns an empty model)."""
        return bool(np.isinf(self.lambda_[0])) and self.lambda_.size == 1

    def coef(self, s: FloatArray | float | None = None) -> tuple[FloatArray, FloatArray]:
        """Intercepts and coefficients, at penalty values ``s`` when given.

        Values of ``s`` between two penalty values of the path are obtained by
        linear interpolation of the coefficients, as ``coef.glmnet`` does.
        """
        if s is None:
            return self.a0.copy(), self.beta.copy()
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        left, right, frac = _lambda_interp(self.lambda_, s_arr)
        a0 = self.a0[left] * frac + self.a0[right] * (1.0 - frac)
        beta = self.beta[:, left] * frac + self.beta[:, right] * (1.0 - frac)
        return a0, beta

    def predict(self, newx: FloatArray, s: FloatArray | float | None = None) -> FloatArray:
        """Linear predictors at ``newx``, one column per penalty value."""
        a0, beta = self.coef(s)
        return np.asarray(newx, dtype=np.float64) @ beta + a0[None, :]


def _lambda_interp(
    lam: FloatArray, s: FloatArray
) -> tuple[NDArray[np.intp], NDArray[np.intp], FloatArray]:
    if lam.size == 1:
        idx = np.zeros(s.size, dtype=np.intp)
        return idx, idx, np.ones(s.size)
    k = lam.size
    with np.errstate(invalid="ignore", divide="ignore"):
        sfrac = (lam[0] - s) / (lam[0] - lam[k - 1])
        lam_t = (lam[0] - lam) / (lam[0] - lam[k - 1])
    sfrac = np.minimum(np.maximum(sfrac, np.min(lam_t)), np.max(lam_t))
    hi = np.searchsorted(lam_t, sfrac, side="left")
    hi = np.clip(hi, 1, k - 1)
    lo = hi - 1
    x_lo, x_hi = lam_t[lo], lam_t[hi]
    with np.errstate(invalid="ignore", divide="ignore"):
        coord = lo + (sfrac - x_lo) / (x_hi - x_lo) * (hi - lo)
    coord = np.where(sfrac == x_hi, hi, np.where(sfrac == x_lo, lo, coord)).astype(np.float64)
    left = np.floor(coord).astype(np.intp)
    right = np.ceil(coord).astype(np.intp)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (sfrac - lam_t[right]) / (lam_t[left] - lam_t[right])
    frac = np.where(left == right, 1.0, frac)
    frac = np.where(np.abs(lam_t[left] - lam_t[right]) < np.finfo(np.float64).eps, 1.0, frac)
    return left, right, frac


def _esum(v: FloatArray) -> float:
    """Sum with the association order of glmnet's compiled reductions.

    glmnet evaluates sums and inner products with four interleaved partial
    sums (elements 0, 4, 8, ...; 1, 5, 9, ...; and so on), combined as
    ``(s0 + s2) + (s1 + s3)``, with the remaining elements added in order.
    For the binomial and Poisson families the first gradient of an unpenalized
    column decides whether the column is updated in the first pass, and that
    gradient can be zero up to rounding error (a binary covariate whose two
    groups have equal mean response), so the association order is reproduced.
    """
    n = v.size
    n2 = n - (n % 2)
    n4 = n - (n % 4)
    if n2 == 0:
        return float(v[0]) if n else 0.0
    if n4:
        lanes = np.add.reduce(v[:n4].reshape(-1, 4), axis=0)
        p0 = float(lanes[0]) + float(lanes[2])
        p1 = float(lanes[1]) + float(lanes[3])
        if n2 > n4:
            p0 += float(v[n4])
            p1 += float(v[n4 + 1])
    else:
        p0 = float(v[0])
        p1 = float(v[1])
    res = p0 + p1
    if n > n2:
        res += float(v[n2])
    return res


def _esum_rows(mat: FloatArray) -> FloatArray:
    """Row sums of ``mat`` with the association order of :func:`_esum`."""
    rows, n = mat.shape
    n2 = n - (n % 2)
    n4 = n - (n % 4)
    if n2 == 0:
        return mat[:, 0].copy() if n else np.zeros(rows)
    if n4:
        lanes = np.add.reduce(mat[:, :n4].reshape(rows, -1, 4).transpose(1, 0, 2), axis=0)
        p0 = lanes[:, 0] + lanes[:, 2]
        p1 = lanes[:, 1] + lanes[:, 3]
        if n2 > n4:
            p0 = p0 + mat[:, n4]
            p1 = p1 + mat[:, n4 + 1]
    else:
        p0 = mat[:, 0]
        p1 = mat[:, 1]
    res = p0 + p1
    if n > n2:
        res = res + mat[:, n2]
    return np.asarray(res, dtype=np.float64)


def _check_columns(x: FloatArray) -> NDArray[np.bool_]:
    """Columns that are not constant."""
    return np.any(x != x[0:1, :], axis=0)


def _penalty(vp: FloatArray, ni: int) -> FloatArray:
    if np.max(vp) <= 0:
        raise GlmnetError("All penalty factors are <= 0")
    vq = np.maximum(0.0, vp)
    return vq * ni / np.sum(vq)


def _soft(u: float, thr: float, denom: float) -> float:
    v = abs(u) - thr
    if v > 0.0:
        return math.copysign(v, u) / denom
    return 0.0


def _active_set_loop(
    coef: list[float],
    intercept: float,
    grad: FloatArray,
    total: float,
    gram: FloatArray,
    hvec: FloatArray,
    wsum: float,
    curv: list[float],
    pen1: list[float],
    pen2: list[float],
    shr: float,
    intr: bool,
    nlp: int,
    maxit: int,
) -> tuple[float, int, bool]:
    """Coordinate descent over the active set of one weighted least-squares problem.

    The passes are those of glmnet over the active coordinates and then the
    intercept.  The gradient of the active coordinates (``grad``) and the sum
    of the working residuals (``total``) are carried through the Gram matrix of
    the active columns instead of the residual vector, which gives the same
    updates in exact arithmetic at a cost that does not depend on the number
    of observations.

    One pass is a Gauss-Seidel sweep.  While no coefficient changes sign,
    reaches zero or leaves zero during a sweep, the soft-thresholding operator
    is affine and the sweep is the solution of a lower-triangular linear
    system, which is evaluated with one matrix product.  A sweep in which the
    pattern would change is carried out coordinate by coordinate.  ``coef`` is
    updated in place.

    Returns the intercept, the number of passes and whether the iteration
    limit was reached.
    """
    size = len(coef)
    m = size + (1 if intr else 0)
    a = np.empty((m, m))
    a[:size, :size] = gram
    if intr:
        a[:size, size] = hvec
        a[size, :size] = hvec
        a[size, size] = wsum
    cv = np.array(curv + ([wsum] if intr else []), dtype=np.float64)
    p1 = np.array(pen1 + ([0.0] if intr else []), dtype=np.float64)
    p2 = np.array(pen2 + ([0.0] if intr else []), dtype=np.float64)
    x = np.array(coef + ([intercept] if intr else []), dtype=np.float64)
    g = np.concatenate([grad, [total]]) if intr else np.array(grad, dtype=np.float64)
    lower = np.tril(a, -1)
    diag_t = cv + p2
    penalized = p1 > 0
    ridge = bool(np.any(p2 != 0))
    rows = a.tolist()
    cv_l, p1_l, p2_l = cv.tolist(), p1.tolist(), p2.tolist()
    copysign = math.copysign
    reduce_min = np.minimum.reduce
    reduce_max = np.maximum.reduce
    failed = False
    while True:
        # Quantities of the current sign pattern: the coordinates that are
        # unpenalized or nonzero, on which a sweep is affine, and the penalized
        # coordinates at zero.
        linear = ~penalized | (x != 0)
        lin_idx = np.flatnonzero(linear)
        zero_idx = np.flatnonzero(~linear)
        tinv = np.linalg.inv(lower[np.ix_(lin_idx, lin_idx)] + np.diag(diag_t[lin_idx]))
        n_lin = lin_idx.size
        n_zero = zero_idx.size
        # One matrix for the three products of a sweep: the change of the
        # gradient of the linear coordinates, the gradient of a zero coordinate
        # at its turn in the sweep, and the change of its gradient.
        stacked = np.ascontiguousarray(
            np.vstack(
                [
                    a[np.ix_(lin_idx, lin_idx)],
                    lower[np.ix_(zero_idx, lin_idx)],
                    a[np.ix_(zero_idx, lin_idx)],
                ]
            )
        )
        sign_l = np.where(penalized[lin_idx], np.sign(x[lin_idx]), 0.0)
        shift = sign_l * p1[lin_idx]
        p2_lin = p2[lin_idx]
        cv_lin = cv[lin_idx]
        p1_z = p1[zero_idx]
        x_l = x[lin_idx]
        g_l = g[lin_idx]
        g_z = g[zero_idx]
        has_zero = n_zero > 0
        done = False
        while True:
            nlp += 1
            rhs = g_l - shift
            if ridge:
                rhs = rhs - p2_lin * x_l
            delta = tinv.dot(rhs)
            new = x_l + delta
            valid = n_lin == 0 or float(reduce_min(sign_l * new)) >= 0.0
            change = stacked.dot(delta)
            if valid and has_zero:
                at_turn = g_z - change[n_lin : n_lin + n_zero]
                valid = float(reduce_max(np.abs(at_turn) - p1_z)) <= 0.0
            if not valid:
                break
            x_l = new
            g_l = g_l - change[:n_lin]
            if has_zero:
                g_z = g_z - change[n_lin + n_zero :]
            dlx = float(reduce_max(cv_lin * delta * delta)) if n_lin else 0.0
            if dlx < shr:
                done = True
                break
            if nlp > maxit:
                failed = True
                done = True
                break
        x[lin_idx] = x_l
        g[lin_idx] = g_l
        g[zero_idx] = g_z
        if done:
            break
        # The sweep that changes the pattern, coordinate by coordinate.
        x_s = x.tolist()
        g_s = g.tolist()
        dlx = 0.0
        for i in range(m):
            bk = x_s[i]
            xvk = cv_l[i]
            if intr and i == size:
                d = g_s[i] / xvk
                new_i = bk + d
            else:
                u = g_s[i] + xvk * bk
                au = abs(u) - p1_l[i]
                new_i = copysign(au, u) / (xvk + p2_l[i]) if au > 0.0 else 0.0
                d = new_i - bk
            if d == 0.0:
                continue
            x_s[i] = new_i
            step = xvk * d * d
            if step > dlx:
                dlx = step
            g_s = [gj - d * rj for gj, rj in zip(g_s, rows[i])]
        x = np.array(x_s)
        g = np.array(g_s)
        if dlx < shr:
            break
        if nlp > maxit:
            failed = True
            break
    coef[:] = x[:size].tolist()
    if intr:
        intercept = float(x[size])
    return intercept, nlp, failed


# ---------------------------------------------------------------------------
# Gaussian family, covariance updating
# ---------------------------------------------------------------------------


def _elnet(
    x: FloatArray,
    y: FloatArray,
    w: FloatArray,
    parm: float,
    vp: FloatArray,
    nlam: int,
    flmin: float,
    ulam: FloatArray,
    thr: float,
    isd: bool,
    intr: bool,
    maxit: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, int, int]:
    no, ni = x.shape
    vq = _penalty(vp, ni)
    ju = _check_columns(x)
    if not np.any(ju):
        raise GlmnetError("All used predictors have zero variance")

    # Standardization: weights normalized to sum to one, columns and response
    # multiplied by the square root of the weights.
    w = w / np.sum(w)
    v = np.sqrt(w)
    xs_std = np.zeros((no, ni))
    xm = np.zeros(ni)
    xs = np.ones(ni)
    xv = np.ones(ni)
    if not intr:
        ym = 0.0
        ys_vec = v * y
        ys = math.sqrt(float(ys_vec @ ys_vec))
        ys_vec = ys_vec / ys
        for j in np.flatnonzero(ju):
            col = v * x[:, j]
            xv[j] = float(col @ col)
            if isd:
                xbq = float(v @ col) ** 2
                vc = xv[j] - xbq
                xs[j] = math.sqrt(vc)
                col = col / xs[j]
                xv[j] = 1.0 + xbq / vc
            xs_std[:, j] = col
    else:
        for j in np.flatnonzero(ju):
            xm[j] = float(w @ x[:, j])
            col = v * (x[:, j] - xm[j])
            xv[j] = float(col @ col)
            if isd:
                xs[j] = math.sqrt(xv[j])
                col = col / xs[j]
                xv[j] = 1.0
            xs_std[:, j] = col
        ym = float(w @ y)
        ys_vec = v * (y - ym)
        ys = math.sqrt(float(ys_vec @ ys_vec))
        ys_vec = ys_vec / ys
    g = xs_std.T @ ys_vec
    g[~ju] = 0.0
    vlam = ulam / ys if flmin >= 1.0 else ulam

    nx = ni
    bta = parm
    omb = 1.0 - bta
    alf = 1.0
    if flmin < 1.0:
        eqs = max(_EPS, flmin)
        alf = eqs ** (1.0 / (nlam - 1))
    rsq = 0.0
    a = [0.0] * ni
    mm = [0] * ni
    ia: list[int] = []
    nin = 0
    nlp = 0
    iz = 0
    mnl = min(_MNLAM, nlam)
    alm = 0.0
    c = np.zeros((ni, nx), order="F")
    xv_l = xv.tolist()
    vq_l = vq.tolist()
    active = np.flatnonzero(ju).tolist()
    xt = np.ascontiguousarray(xs_std.T)
    ao = np.zeros((ni, nlam))
    rsqo = np.zeros(nlam)
    almo = np.zeros(nlam)
    lmu = 0
    jerr = 0

    for m in range(nlam):
        if flmin >= 1.0:
            alm = float(vlam[m])
        elif m > 1:
            alm = alm * alf
        elif m == 0:
            alm = _BIG
        else:
            alm = 0.0
            for j in active:
                if vq_l[j] > 0.0:
                    alm = max(alm, abs(float(g[j])) / vq_l[j])
            alm = alf * alm / max(bta, 1.0e-3)
        dem = alm * omb
        ab = alm * bta
        rsq0 = rsq
        jz = 1
        while True:
            if iz * jz == 0:
                nlp += 1
                dlx = 0.0
                for k in active:
                    ak = a[k]
                    gk = float(g[k])
                    xvk = xv_l[k]
                    new = _soft(gk + ak * xvk, vq_l[k] * ab, xvk + vq_l[k] * dem)
                    if new == ak:
                        continue
                    a[k] = new
                    if mm[k] == 0:
                        nin += 1
                        col = xt @ xt[k]
                        if ia:
                            col[ia] = c[k, : nin - 1]
                        col[k] = xvk
                        c[:, nin - 1] = col
                        mm[k] = nin
                        ia.append(k)
                    delta = new - ak
                    rsq += delta * (2.0 * gk - delta * xvk)
                    dlx = max(xvk * delta * delta, dlx)
                    g -= c[:, mm[k] - 1] * delta
                if dlx < thr:
                    break
                if nlp > maxit:
                    jerr = -(m + 1)
                    break
            iz = 1
            while True:
                nlp += 1
                dlx = 0.0
                for k in ia:
                    ak = a[k]
                    gk = float(g[k])
                    xvk = xv_l[k]
                    new = _soft(gk + ak * xvk, vq_l[k] * ab, xvk + vq_l[k] * dem)
                    if new == ak:
                        continue
                    a[k] = new
                    delta = new - ak
                    rsq += delta * (2.0 * gk - delta * xvk)
                    dlx = max(xvk * delta * delta, dlx)
                    g -= c[:, mm[k] - 1] * delta
                if dlx < thr:
                    break
                if nlp > maxit:
                    jerr = -(m + 1)
                    break
            if jerr != 0:
                break
            jz = 0
        if jerr != 0:
            break
        ao[:, m] = a
        rsqo[m] = rsq
        almo[m] = alm
        lmu = m + 1
        if m + 1 < mnl or flmin >= 1.0:
            continue
        if rsq - rsq0 < _FDEV * rsq:
            break
        if rsq > _DEVMAX:
            break

    beta = ys * ao[:, :lmu] / xs[:, None]
    a0 = ym - beta.T @ xm if intr else np.zeros(lmu)
    return a0, beta, ys * almo[:lmu], rsqo[:lmu], nlp, jerr


# ---------------------------------------------------------------------------
# Standardization shared by the binomial and Poisson families
# ---------------------------------------------------------------------------


def _lstandard(
    x: FloatArray, w: FloatArray, ju: NDArray[np.bool_], isd: bool, intr: bool
) -> tuple[FloatArray, FloatArray, FloatArray]:
    no, ni = x.shape
    xm = np.zeros(ni)
    xs = np.ones(ni)
    out = np.zeros((no, ni))
    for j in np.flatnonzero(ju):
        col = x[:, j]
        if not intr:
            if isd:
                vc = _esum(w * (col * col)) - _esum(w * col) ** 2
                xs[j] = math.sqrt(vc)
                col = col / xs[j]
        else:
            xm[j] = _esum(w * col)
            col = col - xm[j]
            if isd:
                xs[j] = math.sqrt(_esum(w * (col * col)))
                col = col / xs[j]
        out[:, j] = col
    return out, xm, xs


# ---------------------------------------------------------------------------
# Binomial family (two classes, Newton updates of the weights)
# ---------------------------------------------------------------------------


def _lognet(
    x: FloatArray,
    y: FloatArray,
    parm: float,
    vp: FloatArray,
    nlam: int,
    flmin: float,
    ulam: FloatArray,
    shri: float,
    isd: bool,
    intr: bool,
    maxit: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, int, int]:
    no, ni = x.shape
    vq = _penalty(vp, ni)
    ju = _check_columns(x)
    if not np.any(ju):
        raise GlmnetError("All used predictors have zero variance")
    sw = float(no)
    w = np.full(no, 1.0 / no)
    xstd, xm, xs = _lstandard(x, w, ju, isd, intr)
    xt = np.ascontiguousarray(xstd.T)
    xt2 = xt * xt

    fmax = math.log(1.0 / _PMIN - 1.0)
    fmin = -fmax
    vmin = (1.0 + _PMIN) * _PMIN * (1.0 - _PMIN)
    bta = parm
    omb = 1.0 - bta
    q0 = _esum(w * y)
    if q0 <= _PMIN:
        raise GlmnetError("Null probability for class 1 < 1.0e-5")
    if q0 >= 1.0 - _PMIN:
        raise GlmnetError("Null probability for class 1 > 1.0 - 1.0e-5")
    if not intr:
        q0 = 0.5
    bz = math.log(q0 / (1.0 - q0)) if intr else 0.0
    vi = q0 * (1.0 - q0)
    b0 = bz
    v = vi * w
    r = w * (y - q0)
    q = np.full(no, q0)
    xmz = vi
    dev1 = -(bz * q0 + math.log(1.0 - q0))
    dev0 = dev1
    alf = 1.0
    if flmin < 1.0:
        eqs = max(_EPS, flmin)
        alf = eqs ** (1.0 / (nlam - 1))
    mm = [0] * ni
    m_list: list[int] = []
    nlp = 0
    mnl = min(_MNLAM, nlam)
    b = [0.0] * ni
    shr = shri * dev0
    ixx = [False] * ni
    al = 0.0
    active = np.flatnonzero(ju).tolist()
    vq_l = vq.tolist()
    ga = np.abs(_esum_rows(xt * r))
    xv = np.zeros(ni)
    a_out = np.zeros((ni, nlam))
    a0_out = np.zeros(nlam)
    alm = np.zeros(nlam)
    dev = np.zeros(nlam)
    lmu = 0
    jerr = 0

    def cd_pass(indices: list[int], al1: float, al2: float, add: bool) -> float:
        nonlocal b0, r
        dlx = 0.0
        for k in indices:
            if add and not ixx[k]:
                continue
            bk = b[k]
            xvk = float(xv[k])
            gk = _esum(r * xt[k])
            new = _soft(gk + xvk * bk, vq_l[k] * al1, xvk + vq_l[k] * al2)
            d = new - bk
            if abs(d) <= 0.0:
                continue
            b[k] = new
            dlx = max(dlx, xvk * d * d)
            r -= d * v * xt[k]
            if add and mm[k] == 0:
                m_list.append(k)
                mm[k] = len(m_list)
        d = _esum(r) / xmz if intr else 0.0
        if d != 0.0:
            b0 += d
            dlx = max(dlx, xmz * d * d)
            r -= d * v
        return dlx

    for ilm in range(nlam):
        al0 = al
        if flmin >= 1.0:
            al = float(ulam[ilm])
        elif ilm > 1:
            al = al * alf
        elif ilm == 0:
            al = _BIG
        else:
            al0 = 0.0
            for j in active:
                if vq_l[j] > 0.0:
                    al0 = max(al0, float(ga[j]) / vq_l[j])
            al0 = al0 / max(bta, 1.0e-3)
            al = alf * al0
        al2 = al * omb
        al1 = al * bta
        tlam = bta * (2.0 * al - al0)
        for k in active:
            if not ixx[k] and float(ga[k]) > tlam * vq_l[k]:
                ixx[k] = True
        stop = False
        while True:
            # One Newton step: coordinate descent on the weighted least-squares
            # approximation at the current probabilities.
            if nlp > maxit:
                jerr = -(ilm + 1)
                break
            bs0 = b0
            bs = list(b)
            strong = [k for k in active if ixx[k]]
            if strong:
                xv[strong] = _esum_rows(xt2[strong] * v)
            failed = False
            while True:
                nlp += 1
                dlx = cd_pass(active, al1, al2, add=True)
                if dlx < shr:
                    break
                if nlp > maxit:
                    failed = True
                    break
                xa = xt[m_list]
                coef = [b[k] for k in m_list]
                coef_start = np.array(coef)
                b0_start = b0
                b0, nlp, failed = _active_set_loop(
                    coef,
                    b0,
                    xa @ r,
                    _esum(r),
                    (xa * v) @ xa.T,
                    xa @ v,
                    xmz,
                    [float(xv[k]) for k in m_list],
                    [vq_l[k] * al1 for k in m_list],
                    [vq_l[k] * al2 for k in m_list],
                    shr,
                    intr,
                    nlp,
                    maxit,
                )
                for pos, k in enumerate(m_list):
                    b[k] = coef[pos]
                r = r - v * ((np.array(coef) - coef_start) @ xa + (b0 - b0_start))
                if failed:
                    break
            if failed:
                jerr = -(ilm + 1)
                break
            fi = np.full(no, b0)
            if m_list:
                fi = fi + np.array([b[k] for k in m_list]) @ xt[m_list]
            with np.errstate(over="ignore"):
                q = np.where(fi < fmin, 0.0, np.where(fi > fmax, 1.0, 1.0 / (1.0 + np.exp(-fi))))
            v = w * q * (1.0 - q)
            xmz = _esum(v)
            if xmz <= vmin:
                stop = True
                break
            r = w * (y - q)
            if xmz * (b0 - bs0) ** 2 < shr:
                changed = False
                for k in m_list:
                    if float(xv[k]) * (b[k] - bs[k]) ** 2 >= shr:
                        changed = True
                        break
                if not changed:
                    violated = False
                    rest = [k for k in active if not ixx[k]]
                    if rest:
                        ga[rest] = np.abs(_esum_rows(xt[rest] * r))
                        for k in rest:
                            if float(ga[k]) > al1 * vq_l[k]:
                                ixx[k] = True
                                violated = True
                    if not violated:
                        break
        if jerr != 0:
            break
        a_out[:, ilm] = b
        a0_out[ilm] = b0
        alm[ilm] = al
        lmu = ilm + 1
        qc = np.minimum(np.maximum(_PMIN, q), 1.0 - _PMIN)
        devi = -float(np.sum(w * (y * np.log(qc) + (1.0 - y) * np.log(1.0 - qc))))
        dev[ilm] = (dev1 - devi) / dev0
        if stop:
            break
        if ilm + 1 < mnl or flmin >= 1.0:
            continue
        if dev[ilm] > _DEVMAX:
            break
        if dev[ilm] - dev[ilm - 1] < _FDEV:
            break

    beta = a_out[:, :lmu] / xs[:, None]
    a0 = a0_out[:lmu] - beta.T @ xm if intr else np.zeros(lmu)
    return a0, beta, alm[:lmu], dev[:lmu], 2.0 * sw * dev0, nlp, jerr


# ---------------------------------------------------------------------------
# Poisson family
# ---------------------------------------------------------------------------


def _fishnet(
    x: FloatArray,
    y: FloatArray,
    weights: FloatArray,
    parm: float,
    vp: FloatArray,
    nlam: int,
    flmin: float,
    ulam: FloatArray,
    shri: float,
    isd: bool,
    intr: bool,
    maxit: int,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, int, int]:
    no, ni = x.shape
    vq = _penalty(vp, ni)
    if np.min(y) < 0.0:
        raise GlmnetError("Negative response values - should be counts")
    ju = _check_columns(x)
    if not np.any(ju):
        raise GlmnetError("All used predictors have zero variance")
    ww = np.maximum(0.0, weights)
    sw = _esum(ww)
    if sw <= 0.0:
        raise GlmnetError("No positive observation weights")
    qw = ww / sw
    xstd, xm, xs = _lstandard(x, qw, ju, isd, intr)
    xt = np.ascontiguousarray(xstd.T)
    xt2 = xt * xt

    sml = _FDEV * 10.0
    bta = parm
    omb = 1.0 - bta
    t = qw * y
    yb = _esum(t)
    fmax = math.log(np.finfo(np.float64).max * 0.1)
    if intr:
        w = qw * yb
        az = math.log(yb)
        f = np.full(no, az)
        dv0 = yb * (az - 1.0)
    else:
        w = qw.copy()
        az = 0.0
        f = np.zeros(no)
        dv0 = -1.0
    wr = t - w
    v0 = yb if intr else 1.0
    positive = t > 0.0
    dvr = -yb + float(np.sum(t[positive] * np.log(y[positive]))) - dv0
    dev0 = dvr
    alf = 1.0
    if flmin < 1.0:
        eqs = max(_EPS, flmin)
        alf = eqs ** (1.0 / (nlam - 1))
    mm = [0] * ni
    m_list: list[int] = []
    nlp = 0
    mnl = min(_MNLAM, nlam)
    shr = shri * dev0
    ixx = [False] * ni
    al = 0.0
    a = [0.0] * ni
    active = np.flatnonzero(ju).tolist()
    vq_l = vq.tolist()
    ga = np.abs(_esum_rows(xt * wr))
    vv = np.zeros(ni)
    ca = np.zeros((ni, nlam))
    a0_out = np.zeros(nlam)
    alm = np.zeros(nlam)
    dev = np.zeros(nlam)
    lmu = 0
    jerr = 0

    def cd_pass(indices: list[int], al1: float, al2: float, add: bool) -> float:
        nonlocal az, wr, f
        dlx = 0.0
        for k in indices:
            if add and not ixx[k]:
                continue
            ak = a[k]
            vk = float(vv[k])
            new = _soft(_esum(wr * xt[k]) + vk * ak, vq_l[k] * al1, vk + vq_l[k] * al2)
            if new == ak:
                continue
            a[k] = new
            d = new - ak
            dlx = max(dlx, vk * d * d)
            wr -= d * w * xt[k]
            f += d * xt[k]
            if add and mm[k] == 0:
                m_list.append(k)
                mm[k] = len(m_list)
        if intr:
            d = _esum(wr) / v0
            az += d
            dlx = max(dlx, v0 * d * d)
            wr -= d * w
            f += d
        return dlx

    for ilm in range(nlam):
        al0 = al
        if flmin >= 1.0:
            al = float(ulam[ilm])
        elif ilm > 1:
            al = al * alf
        elif ilm == 0:
            al = _BIG
        else:
            al0 = 0.0
            for j in active:
                if vq_l[j] > 0.0:
                    al0 = max(al0, float(ga[j]) / vq_l[j])
            al0 = al0 / max(bta, 1.0e-3)
            al = alf * al0
        al2 = al * omb
        al1 = al * bta
        tlam = bta * (2.0 * al - al0)
        for k in active:
            if not ixx[k] and float(ga[k]) > tlam * vq_l[k]:
                ixx[k] = True
        while True:
            if nlp > maxit:
                jerr = -(ilm + 1)
                break
            az0 = az
            a_start = list(a)
            strong = [k for k in active if ixx[k]]
            if strong:
                vv[strong] = _esum_rows(xt2[strong] * w)
            failed = False
            while True:
                nlp += 1
                dlx = cd_pass(active, al1, al2, add=True)
                if dlx < shr:
                    break
                if nlp > maxit:
                    failed = True
                    break
                xa = xt[m_list]
                coef = [a[k] for k in m_list]
                coef_start = np.array(coef)
                az_start = az
                az, nlp, failed = _active_set_loop(
                    coef,
                    az,
                    xa @ wr,
                    _esum(wr),
                    (xa * w) @ xa.T,
                    xa @ w,
                    v0,
                    [float(vv[k]) for k in m_list],
                    [vq_l[k] * al1 for k in m_list],
                    [vq_l[k] * al2 for k in m_list],
                    shr,
                    intr,
                    nlp,
                    maxit,
                )
                for pos, k in enumerate(m_list):
                    a[k] = coef[pos]
                change = (np.array(coef) - coef_start) @ xa + (az - az_start)
                wr = wr - w * change
                f = f + change
                if failed:
                    break
            if failed:
                jerr = -(ilm + 1)
                break
            with np.errstate(over="ignore"):
                w = qw * np.exp(np.sign(f) * np.minimum(np.abs(f), fmax))
            v0 = _esum(w)
            wr = t - w
            if v0 * (az - az0) ** 2 < shr:
                changed = False
                for k in m_list:
                    if float(vv[k]) * (a[k] - a_start[k]) ** 2 >= shr:
                        changed = True
                        break
                if not changed:
                    violated = False
                    rest = [k for k in active if not ixx[k]]
                    if rest:
                        ga[rest] = np.abs(_esum_rows(xt[rest] * wr))
                        for k in rest:
                            if float(ga[k]) > al1 * vq_l[k]:
                                ixx[k] = True
                                violated = True
                    if not violated:
                        break
        if jerr != 0:
            break
        ca[:, ilm] = a
        a0_out[ilm] = az
        alm[ilm] = al
        lmu = ilm + 1
        dev[ilm] = (float(t @ f) - v0 - dv0) / dvr
        if ilm + 1 < mnl or flmin >= 1.0:
            continue
        if (dev[ilm] - dev[ilm - mnl + 1]) / dev[ilm] < sml:
            break
        if dev[ilm] > _DEVMAX:
            break

    beta = ca[:, :lmu] / xs[:, None]
    a0 = a0_out[:lmu] - beta.T @ xm if intr else np.zeros(lmu)
    return a0, beta, alm[:lmu], dev[:lmu], 2.0 * sw * dev0, nlp, jerr


# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------


def glmnet(
    x: FloatArray,
    y: FloatArray,
    family: str = "gaussian",
    weights: FloatArray | None = None,
    alpha: float = 1.0,
    nlambda: int = 100,
    lambda_min_ratio: float | None = None,
    lambda_: FloatArray | float | None = None,
    standardize: bool = True,
    intercept: bool = True,
    thresh: float = 1e-7,
    penalty_factor: FloatArray | None = None,
    maxit: int = 100000,
) -> GlmnetFit:
    """Fit a lasso or elastic-net path as ``glmnet::glmnet`` does.

    Parameters
    ----------
    x : ndarray, shape (n, p)
        Design matrix with at least two columns.
    y : ndarray, shape (n,)
        Response; 0/1 for the binomial family and counts for the Poisson family.
    family : {"gaussian", "binomial", "poisson"}
        Response family.
    weights : ndarray, optional
        Observation weights.
    alpha : float
        Elastic-net mixing parameter (1 is the lasso).
    nlambda, lambda_min_ratio : int, float
        Length of the penalty sequence and ratio of its smallest to its largest
        value, used when ``lambda_`` is not supplied.  The default ratio is
        0.01 when ``n < p`` and ``1e-4`` otherwise.
    lambda_ : ndarray or float, optional
        Penalty values; they are used in decreasing order.
    standardize, intercept : bool
        Whether the columns are scaled to unit variance and whether an
        intercept is fitted.
    thresh : float
        Convergence threshold of the coordinate descent.
    penalty_factor : ndarray, optional
        Penalty factors of the columns; they are rescaled to sum to ``p``.
    maxit : int
        Maximum number of passes over the coordinates.

    Returns
    -------
    GlmnetFit

    Raises
    ------
    GlmnetError
        Under the conditions for which glmnet signals an error.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[1] <= 1:
        raise GlmnetError("x should be a matrix with 2 or more columns")
    nobs, nvars = x.shape
    if y.size != nobs:
        raise GlmnetError("number of observations in y not equal to the number of rows of x")
    w = np.ones(nobs) if weights is None else np.asarray(weights, dtype=np.float64)
    vp = np.ones(nvars) if penalty_factor is None else np.asarray(penalty_factor, np.float64)
    if lambda_ is None:
        if lambda_min_ratio is None:
            lambda_min_ratio = 0.01 if nobs < nvars else 1e-4
        flmin = float(lambda_min_ratio)
        ulam = np.zeros(1)
        nlam = int(nlambda)
    else:
        flmin = 1.0
        ulam = np.sort(np.atleast_1d(np.asarray(lambda_, dtype=np.float64)))[::-1]
        if np.any(ulam < 0):
            raise GlmnetError("lambdas should be non-negative")
        nlam = ulam.size

    if family == "gaussian":
        ybar = float(np.sum(w * y) / np.sum(w)) if intercept else 0.0
        nulldev = float(np.sum(w * (y - ybar) ** 2))
        if nulldev == 0:
            raise GlmnetError("y is constant; gaussian glmnet fails at standardization step")
        a0, beta, lam, dev, nlp, jerr = _elnet(
            x, y, w, alpha, vp, nlam, flmin, ulam, thresh, standardize, intercept, maxit
        )
    elif family == "binomial":
        classes, counts = np.unique(y, return_counts=True)
        if classes.size != 2:
            raise GlmnetError("the binomial family requires a response with two classes")
        if np.min(counts) <= 1:
            raise GlmnetError("one binomial class has 1 or 0 observations; not allowed")
        if weights is not None and not np.all(w == w[0]):
            raise NotImplementedError(
                "observation weights are not implemented for the binomial family"
            )
        ind = (y == classes[1]).astype(np.float64)
        a0, beta, lam, dev, nulldev, nlp, jerr = _lognet(
            x, ind, alpha, vp, nlam, flmin, ulam, thresh, standardize, intercept, maxit
        )
    elif family == "poisson":
        if np.any(y < 0):
            raise GlmnetError("negative responses encountered; not permitted for Poisson family")
        a0, beta, lam, dev, nulldev, nlp, jerr = _fishnet(
            x, y, w, alpha, vp, nlam, flmin, ulam, thresh, standardize, intercept, maxit
        )
    else:
        raise ValueError(f"unknown family {family!r}")

    if lam.size == 0:
        return GlmnetFit(
            np.zeros(1),
            np.zeros((nvars, 1)),
            np.array([np.inf]),
            np.zeros(1),
            nulldev,
            nlp,
            jerr,
            family,
        )
    if lambda_ is None and lam.size > 2:
        lam = lam.copy()
        lam[0] = math.exp(2.0 * math.log(lam[1]) - math.log(lam[2]))
    return GlmnetFit(a0, beta, lam, dev, nulldev, nlp, jerr, family)


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------


@dataclass
class CvGlmnetFit:
    """Result of :func:`cv_glmnet`.

    Attributes
    ----------
    lambda_ : ndarray
        Penalty values of the full path.
    cvm, cvsd : ndarray
        Mean cross-validated error and its standard error.
    lambda_min, lambda_1se : float
        Penalty value of the smallest mean error, and the largest penalty
        value whose mean error is within one standard error of it.
    index_min, index_1se : int
        Their positions in ``lambda_``.
    glmnet_fit : GlmnetFit
        The path on all observations.
    """

    lambda_: FloatArray
    cvm: FloatArray
    cvsd: FloatArray
    lambda_min: float
    lambda_1se: float
    index_min: int
    index_1se: int
    glmnet_fit: GlmnetFit

    def coef(self, rule: str = "lambda.1se") -> tuple[float, FloatArray]:
        """Intercept and coefficients at the selected penalty value."""
        idx = self.index_1se if rule == "lambda.1se" else self.index_min
        return float(self.glmnet_fit.a0[idx]), self.glmnet_fit.beta[:, idx].copy()


def _weighted_mean(values: FloatArray, w: FloatArray) -> float:
    keep = ~np.isnan(values)
    wk = w[keep]
    vk = values[keep]
    return float(np.sum((vk * wk)[wk != 0]) / np.sum(wk)) if wk.size else float("nan")


def cv_glmnet(
    x: FloatArray,
    y: FloatArray,
    foldid: NDArray[np.intp],
    family: str = "gaussian",
    alpha: float = 1.0,
    standardize: bool = True,
    intercept: bool = True,
    penalty_factor: FloatArray | None = None,
    thresh: float = 1e-7,
) -> CvGlmnetFit:
    """Cross-validated penalty selection as ``glmnet::cv.glmnet`` performs it.

    The loss is the squared error for the gaussian family and the deviance for
    the binomial and Poisson families.  Fold errors are averaged within folds
    and then across folds weighted by the fold sizes; when there are fewer than
    three observations per fold the observations are pooled instead.

    Parameters
    ----------
    x, y : ndarray
        Design matrix and response.
    foldid : ndarray of int
        Fold of every observation, numbered from 1.
    family, alpha, standardize, intercept, penalty_factor, thresh
        As in :func:`glmnet`.

    Returns
    -------
    CvGlmnetFit
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    foldid = np.asarray(foldid, dtype=np.intp)
    n = x.shape[0]
    nfolds = int(np.max(foldid))
    if nfolds < 3:
        raise GlmnetError("nfolds must be bigger than 3; nfolds=10 recommended")
    kwargs = {
        "family": family,
        "alpha": alpha,
        "standardize": standardize,
        "intercept": intercept,
        "penalty_factor": penalty_factor,
        "thresh": thresh,
    }
    full = glmnet(x, y, **kwargs)  # type: ignore[arg-type]
    lam = full.lambda_
    nlam = lam.size
    predmat = np.full((n, nlam), np.nan)
    for i in range(1, nfolds + 1):
        which = foldid == i
        fit_i = glmnet(x[~which], y[~which], **kwargs)  # type: ignore[arg-type]
        predmat[which] = fit_i.predict(x[which], s=lam)

    weights = np.ones(n)
    if family == "gaussian":
        cvraw = (y[:, None] - predmat) ** 2
    elif family == "binomial":
        classes = np.unique(y)
        y2 = (y == classes[1]).astype(np.float64)
        with np.errstate(over="ignore"):
            prob = 1.0 / (1.0 + np.exp(-predmat))
        prob = np.minimum(np.maximum(prob, 1e-5), 1.0 - 1e-5)
        lp = (1.0 - y2)[:, None] * np.log(1.0 - prob) + y2[:, None] * np.log(prob)
        cvraw = 2.0 * (0.0 - lp)
    elif family == "poisson":
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            deveta = y[:, None] * predmat - np.exp(predmat)
            devy = np.where(y == 0, 0.0, y * np.log(np.where(y == 0, 1.0, y)) - y)
        cvraw = 2.0 * (devy[:, None] - deveta)
    else:
        raise ValueError(f"unknown family {family!r}")

    grouped = n / nfolds >= 3
    if grouped:
        cvraw = np.where(np.isinf(cvraw), np.nan, cvraw)
        fold_err = np.full((nfolds, nlam), np.nan)
        fold_w = np.zeros(nfolds)
        for i in range(1, nfolds + 1):
            which = foldid == i
            fold_w[i - 1] = float(np.sum(weights[which]))
            for col in range(nlam):
                fold_err[i - 1, col] = _weighted_mean(cvraw[which, col], weights[which])
        raw, wts, count = fold_err, fold_w, np.full(nlam, float(nfolds))
    else:
        raw, wts = cvraw, weights
        count = n - np.sum(np.isnan(predmat), axis=0).astype(np.float64)
    cvm = np.array([_weighted_mean(raw[:, col], wts) for col in range(nlam)])
    with np.errstate(invalid="ignore", divide="ignore"):
        cvsd = np.sqrt(
            np.array([_weighted_mean((raw[:, col] - cvm[col]) ** 2, wts) for col in range(nlam)])
            / (count - 1.0)
        )
    keep = ~np.isnan(cvsd)
    lam_k, cvm_k, cvsd_k = lam[keep], cvm[keep], cvsd[keep]
    cvmin = np.nanmin(cvm_k)
    lambda_min = float(np.max(lam_k[cvm_k <= cvmin]))
    idmin = int(np.flatnonzero(lam_k == lambda_min)[0])
    semin = cvm_k[idmin] + cvsd_k[idmin]
    lambda_1se = float(np.max(lam_k[cvm_k <= semin]))
    index_min = int(np.flatnonzero(lam == lambda_min)[0])
    index_1se = int(np.flatnonzero(lam == lambda_1se)[0])
    return CvGlmnetFit(lam_k, cvm_k, cvsd_k, lambda_min, lambda_1se, index_min, index_1se, full)
