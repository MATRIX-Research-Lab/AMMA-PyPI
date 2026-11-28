"""Least squares by the Householder QR decomposition that R uses.

``qr_decompose`` transcribes LINPACK ``dqrdc2`` (the routine behind ``qr``,
``lm.fit`` and ``glm.fit`` in R), including its limited column pivoting: a
column whose norm falls below ``tol`` times its original norm is moved to the
end, and the rank is the number of columns that were not moved.  The functions
built on it return the quantities of ``lm.fit``, ``lm.wfit``, ``qr.coef`` and
``qr.resid`` with the same treatment of rank-deficient designs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lapack

FloatArray = NDArray[np.float64]


@dataclass
class QR:
    """Householder QR decomposition in the compact LINPACK layout.

    Attributes
    ----------
    qr : ndarray
        The upper triangle holds ``R``; the entries below the diagonal hold the
        Householder vectors.
    qraux : ndarray
        The leading entries of the Householder vectors.
    pivot : ndarray of int
        Zero-based column order after pivoting.
    rank : int
        Numerical rank.
    """

    qr: FloatArray
    qraux: FloatArray
    pivot: NDArray[np.intp]
    rank: int


def qr_decompose(x: FloatArray, tol: float = 1e-7) -> QR:
    """QR decomposition with the limited pivoting of LINPACK ``dqrdc2``."""
    a = np.array(x, dtype=np.float64, order="F", copy=True)
    n, p = a.shape
    pivot = np.arange(p)
    qraux = np.sqrt(np.sum(a * a, axis=0))
    work1 = qraux.copy()
    work2 = np.where(qraux == 0.0, 1.0, qraux)
    lup = min(n, p)
    k = p + 1
    for ell in range(lup):
        while ell + 1 < k and qraux[ell] < work2[ell] * tol:
            col = a[:, ell].copy()
            a[:, ell : p - 1] = a[:, ell + 1 : p]
            a[:, p - 1] = col
            for arr in (pivot, qraux, work1, work2):
                first = arr[ell]
                arr[ell : p - 1] = arr[ell + 1 : p]
                arr[p - 1] = first
            k -= 1
        if ell == n - 1:
            break
        nrmxl = math.sqrt(float(np.sum(a[ell:, ell] ** 2)))
        if nrmxl == 0.0:
            continue
        if a[ell, ell] != 0.0:
            nrmxl = math.copysign(nrmxl, a[ell, ell])
        a[ell:, ell] /= nrmxl
        a[ell, ell] = 1.0 + a[ell, ell]
        for j in range(ell + 1, p):
            t = -float(a[ell:, ell] @ a[ell:, j]) / a[ell, ell]
            a[ell:, j] += t * a[ell:, ell]
            if qraux[j] == 0.0:
                continue
            tt = 1.0 - (abs(a[ell, j]) / qraux[j]) ** 2
            tt = max(tt, 0.0)
            if abs(tt) < 1e-6:
                qraux[j] = math.sqrt(float(np.sum(a[ell + 1 :, j] ** 2)))
                work1[j] = qraux[j]
            else:
                qraux[j] = qraux[j] * math.sqrt(tt)
        qraux[ell] = a[ell, ell]
        a[ell, ell] = -nrmxl
    rank = min(k - 1, n)
    return QR(a, qraux, pivot, rank)


def _qty(qr: QR, y: FloatArray) -> FloatArray:
    """Apply the transposed orthogonal factor to ``y``."""
    a = qr.qr
    n = a.shape[0]
    out = np.array(y, dtype=np.float64, copy=True)
    for j in range(min(qr.rank, n - 1)):
        if qr.qraux[j] == 0.0:
            continue
        v = a[j:, j].copy()
        v[0] = qr.qraux[j]
        t = -(v @ out[j:]) / v[0]
        out[j:] += np.multiply.outer(v, t) if out.ndim > 1 else t * v
    return out


def _qy(qr: QR, y: FloatArray) -> FloatArray:
    """Apply the orthogonal factor to ``y``."""
    a = qr.qr
    n = a.shape[0]
    out = np.array(y, dtype=np.float64, copy=True)
    for j in range(min(qr.rank, n - 1) - 1, -1, -1):
        if qr.qraux[j] == 0.0:
            continue
        v = a[j:, j].copy()
        v[0] = qr.qraux[j]
        t = -(v @ out[j:]) / v[0]
        out[j:] += np.multiply.outer(v, t) if out.ndim > 1 else t * v
    return out


def _back_substitute(r: FloatArray, rhs: FloatArray) -> FloatArray:
    """Solve the upper triangular system ``r b = rhs`` column by column."""
    k = r.shape[0]
    b = np.array(rhs, dtype=np.float64, copy=True)
    for j in range(k - 1, -1, -1):
        b[j] = b[j] / r[j, j]
        if j > 0:
            b[:j] -= np.multiply.outer(r[:j, j], b[j]) if b.ndim > 1 else b[j] * r[:j, j]
    return b


def qr_coef(qr: QR, y: FloatArray) -> FloatArray:
    """Least-squares coefficients in the original column order.

    The coefficient of a column that the pivoting moved beyond the rank is
    ``NaN``, as in ``qr.coef``.
    """
    p = qr.qr.shape[1]
    k = qr.rank
    y = np.asarray(y, dtype=np.float64)
    qty = _qty(qr, y)
    shape = (p,) + y.shape[1:]
    coef = np.full(shape, np.nan)
    if k > 0:
        coef[qr.pivot[:k]] = _back_substitute(qr.qr[:k, :k], qty[:k])
    return coef


def qr_resid(qr: QR, y: FloatArray) -> FloatArray:
    """Residuals of the least-squares projection of ``y`` on the decomposed columns."""
    qty = _qty(qr, np.asarray(y, dtype=np.float64))
    qty[: qr.rank] = 0.0
    return _qy(qr, qty)


@dataclass
class LmFit:
    """Result of :func:`lm_fit`.

    Attributes
    ----------
    coefficients : ndarray
        Coefficients in the original column order, ``NaN`` for aliased columns.
    residuals : ndarray
        Residuals on the scale of the response.
    rank : int
        Numerical rank of the (weighted) design.
    qr : QR
        The decomposition of the (weighted) design.
    """

    coefficients: FloatArray
    residuals: FloatArray
    rank: int
    qr: QR


def lm_fit(x: FloatArray, y: FloatArray, tol: float = 1e-7) -> LmFit:
    """Least-squares fit with the conventions of ``lm.fit``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    qr = qr_decompose(x, tol)
    coef = qr_coef(qr, y)
    resid = qr_resid(qr, y)
    return LmFit(coef, resid, qr.rank, qr)


def lm_wfit(x: FloatArray, y: FloatArray, w: FloatArray, tol: float = 1e-7) -> LmFit:
    """Weighted least-squares fit with the conventions of ``lm.wfit``.

    All weights are assumed positive.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    root = np.sqrt(np.asarray(w, dtype=np.float64))
    qr = qr_decompose(x * root[:, None], tol)
    coef = qr_coef(qr, y * root)
    resid = qr_resid(qr, y * root) / root
    return LmFit(coef, resid, qr.rank, qr)


def chol2inv_from_qr(qr: QR) -> FloatArray:
    """Inverse of ``R'R`` for the leading ``rank`` columns of the decomposition."""
    k = qr.rank
    r = np.triu(qr.qr[:k, :k])
    rinv = _back_substitute(r, np.eye(k))
    return rinv @ rinv.T


def solve_checked(a: FloatArray, b: FloatArray | None = None) -> FloatArray | None:
    """Solve ``a x = b`` (or invert ``a``) with the singularity rule of R's ``solve``.

    Returns ``None`` where R signals an error: an exactly singular matrix, or a
    reciprocal condition number below machine epsilon.
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        return None
    if not np.all(np.isfinite(a)):
        return None
    n = a.shape[0]
    rhs = np.eye(n) if b is None else np.asarray(b, dtype=np.float64)
    lu, piv, info = lapack.dgetrf(a)
    if info != 0:
        return None
    anorm = float(np.max(np.sum(np.abs(a), axis=0))) if n else 0.0
    rcond, info2 = lapack.dgecon(lu, anorm, norm="1")
    if info2 != 0 or rcond < np.finfo(np.float64).eps:
        return None
    x, info3 = lapack.dgetrs(lu, piv, rhs)
    if info3 != 0:
        return None
    return x


def qr_solve(a: FloatArray, b: FloatArray, tol: float = 1e-7) -> FloatArray | None:
    """Solve ``a x = b`` by QR as ``qr.solve`` does; ``None`` for a rank-deficient ``a``."""
    a = np.asarray(a, dtype=np.float64)
    qr = qr_decompose(a, tol)
    if qr.rank != min(a.shape):
        return None
    return qr_coef(qr, np.asarray(b, dtype=np.float64))
