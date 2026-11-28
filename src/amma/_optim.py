"""Quasi-Newton minimization with the algorithm of R's ``optim(method = "BFGS")``.

``vmmin`` is a transcription of the variable-metric routine of R (``vmmin`` in
``src/appl/optim.c``): the inverse-Hessian update, the backtracking line
search with step reduction factor 0.2 and acceptance constant ``1e-4``, the
relative-change stopping rule, and the restart rules are those of the C
routine, so that the sequence of iterates agrees with R up to floating-point
error.  ``optimhess`` reproduces the central-difference Hessian that
``optim(hessian = TRUE)`` and ``optimHess`` compute from the gradient.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_STEPREDN = 0.2
_ACCTOL = 0.0001
_RELTEST = 10.0
#: Default relative tolerance of ``optim``: ``sqrt(.Machine$double.eps)``.
RELTOL = math.sqrt(np.finfo(np.float64).eps)


class NonFiniteInitialValue(ValueError):
    """The objective is not finite at the starting value."""


@dataclass
class VmminResult:
    """Result of :func:`vmmin`.

    Attributes
    ----------
    par : ndarray
        The final parameter vector.
    value : float
        The objective at ``par`` as reported by ``optim``.
    convergence : int
        ``0`` when the iteration stopped before ``maxit``, ``1`` otherwise.
    fn_count, gr_count : int
        Numbers of objective and gradient evaluations.
    """

    par: FloatArray
    value: float
    convergence: int
    fn_count: int
    gr_count: int


def vmmin(
    par: FloatArray,
    fn: Callable[[FloatArray], float],
    gr: Callable[[FloatArray], FloatArray],
    maxit: int = 100,
    abstol: float = -math.inf,
    reltol: float = RELTOL,
) -> VmminResult:
    """Minimize ``fn`` by the BFGS method of R's ``optim``.

    Parameters
    ----------
    par : ndarray
        Starting value.
    fn : callable
        Objective function of the parameter vector.
    gr : callable
        Gradient of the objective.
    maxit : int
        Maximum number of iterations (gradient evaluations).
    abstol, reltol : float
        Absolute and relative convergence tolerances of ``optim``.

    Returns
    -------
    VmminResult

    Raises
    ------
    NonFiniteInitialValue
        When the objective is not finite at ``par``.
    """
    b = np.array(par, dtype=np.float64, copy=True)
    n = b.size
    if maxit <= 0:
        return VmminResult(b, float(fn(b)), 0, 0, 0)

    f = float(fn(b))
    if not math.isfinite(f):
        raise NonFiniteInitialValue("initial value in 'vmmin' is not finite")
    fmin = f
    funcount = 1
    gradcount = 1
    g = np.asarray(gr(b), dtype=np.float64)
    iteration = 1
    ilast = gradcount
    bmat = np.eye(n)
    count = 0

    while True:
        if ilast == gradcount:
            bmat = np.eye(n)
        x = b.copy()
        c = g.copy()
        t = -(bmat @ c)
        gradproj = float(t @ c)

        if gradproj < 0.0:
            steplength = 1.0
            accpoint = False
            while True:
                b = x + steplength * t
                count = int(np.count_nonzero((_RELTEST + x) == (_RELTEST + b)))
                if count < n:
                    f = float(fn(b))
                    funcount += 1
                    accpoint = math.isfinite(f) and (f <= fmin + gradproj * steplength * _ACCTOL)
                    if not accpoint:
                        steplength *= _STEPREDN
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - fmin) > reltol * (abs(fmin) + reltol)
            if not enough:
                count = n
                fmin = f
            if count < n:
                fmin = f
                g = np.asarray(gr(b), dtype=np.float64)
                gradcount += 1
                iteration += 1
                t = steplength * t
                c = g - c
                d1 = float(t @ c)
                if d1 > 0:
                    xv = bmat @ c
                    d2 = 1.0 + float(xv @ c) / d1
                    bmat = bmat + (d2 * np.outer(t, t) - np.outer(xv, t) - np.outer(t, xv)) / d1
                else:
                    ilast = gradcount
            else:
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if iteration >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount
        if count == n and ilast == gradcount:
            break

    convergence = 0 if iteration < maxit else 1
    return VmminResult(b, fmin, convergence, funcount, gradcount)


def optimhess(
    par: FloatArray,
    gr: Callable[[FloatArray], FloatArray],
    ndeps: float = 1e-3,
) -> FloatArray:
    """Hessian by central differences of the gradient, as ``optimHess`` computes it.

    Parameters
    ----------
    par : ndarray
        Point of evaluation.
    gr : callable
        Gradient of the objective.
    ndeps : float
        Step of the finite difference (the ``ndeps`` control value of ``optim``).

    Returns
    -------
    ndarray
        The symmetrized Hessian.
    """
    dpar = np.array(par, dtype=np.float64, copy=True)
    n = dpar.size
    hess = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        eps = ndeps
        dpar[i] = dpar[i] + eps
        df1 = np.asarray(gr(dpar), dtype=np.float64).copy()
        dpar[i] = dpar[i] - 2 * eps
        df2 = np.asarray(gr(dpar), dtype=np.float64).copy()
        hess[i, :] = (df1 - df2) / (2 * eps)
        dpar[i] = dpar[i] + eps
    return 0.5 * (hess + hess.T)
