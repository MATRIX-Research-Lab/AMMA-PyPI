"""Penalized proportional-odds regression with the algorithm of the R package ordinalNet.

The model is the cumulative-logit model with parallel terms,
``logit P(Y <= k) = theta_k + x'b``, fitted by the lasso-penalized
iteratively reweighted least squares of ordinalNet: an outer loop that forms
the score and the expected information at the current probabilities, an inner
coordinate descent on the quadratic approximation with an active set and a
check of the optimality conditions of the inactive coordinates, and step
halving when the objective increases.  The tolerances, iteration limits and
the order of the operations are those of ``ordinalNet::ordinalNet`` with its
default arguments, a supplied penalty sequence and ``standardize = TRUE``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._glm import _Binomial

FloatArray = NDArray[np.float64]

_PMIN = 1e-8
_STOP_THRESH = 1e-8
_THRESH_OUT = 1e-8
_THRESH_IN = 1e-8
_MAXITER_OUT = 100
_MAXITER_IN = 100


@dataclass
class OrdinalNetFit:
    """Path of penalized proportional-odds fits.

    Attributes
    ----------
    coefs : ndarray, shape (L, K - 1 + p)
        Cutpoints, then slopes on the original scale of the columns, in the
        parametrization ``logit P(Y <= k) = theta_k + x'b``.
    lambda_vals : ndarray, shape (L,)
        Penalty values, decreasing.
    loglik : ndarray, shape (L,)
        Log-likelihood of every fit.
    n_nonzero : ndarray of int, shape (L,)
        Number of nonzero coefficients, cutpoints included.
    iter_out, iter_in : ndarray of int
        Numbers of outer iterations, and of inner iterations in the last outer
        iteration.
    """

    coefs: FloatArray
    lambda_vals: FloatArray
    loglik: FloatArray
    n_nonzero: NDArray[np.intp]
    iter_out: NDArray[np.intp]
    iter_in: NDArray[np.intp]


def _probabilities(eta: FloatArray) -> FloatArray:
    """Probabilities of the first ``K - 1`` categories from the cumulative predictors."""
    delta = _Binomial.linkinv(eta)
    out = delta.copy()
    out[:, 1:] = delta[:, 1:] - delta[:, :-1]
    return out


def _loglik(p_mat: FloatArray, y_mat: FloatArray) -> float:
    full = np.column_stack([p_mat, 1.0 - np.sum(p_mat, axis=1)])
    if np.any(full < 0):
        return -math.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        ll = np.where(y_mat == 0, 0.0, y_mat * np.log(full))
    return float(np.sum(ll))


def _penalty(beta: FloatArray, lambda_mod: FloatArray) -> float:
    return float(np.sum(np.abs(beta) * np.where(beta == 0, 0.0, lambda_mod)))


def _score_info(
    x: FloatArray, y_mat: FloatArray, p_mat: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Score and expected information at the current probabilities."""
    n, n_lev = y_mat.shape
    k = n_lev - 1
    n_var = x.shape[1]
    full = np.column_stack([p_mat, 1.0 - np.sum(p_mat, axis=1)])
    full = np.where(full < _PMIN, _PMIN, full)
    full = full / np.sum(full, axis=1)[:, None]
    p_last = full[:, k]
    p = full[:, :k]
    d = np.where(y_mat[:, k] == 0, 0.0, y_mat[:, k] / p_last)
    u = np.where(y_mat[:, :k] == 0, 0.0, y_mat[:, :k] / p)
    u_minus_d = u - d[:, None]
    wp = 1.0 / p
    wp_last = 1.0 / p_last
    eta = _Binomial.linkfun(np.cumsum(p, axis=1))
    mu_eta = _Binomial.mu_eta(eta)
    # q[i, r, c] = d p_ir / d eta_ic: mu_eta on the diagonal and its negative
    # on the first subdiagonal.
    q = np.zeros((n, k, k))
    idx = np.arange(k)
    q[:, idx, idx] = mu_eta
    if k > 1:
        q[:, idx[1:], idx[:-1]] = -mu_eta[:, :-1]
    a = np.einsum("irc,ir->ic", q, u_minus_d)
    sig_inv = wp_last[:, None, None] + np.zeros((n, k, k))
    sig_inv[:, idx, idx] += wp
    w = np.einsum("ira,irs,isb->iab", q, sig_inv, q)
    n_coef = k + n_var
    score = np.empty(n_coef)
    score[:k] = np.sum(a, axis=0)
    score[k:] = x.T @ np.sum(a, axis=1)
    info = np.empty((n_coef, n_coef))
    info[:k, :k] = np.sum(w, axis=0)
    cross = np.sum(w, axis=2).T @ x
    info[:k, k:] = cross
    info[k:, :k] = cross.T
    info[k:, k:] = (x * np.sum(w, axis=(1, 2))[:, None]).T @ x
    return score, info


def _cd_in(
    wtsum: float,
    beta: FloatArray,
    score: FloatArray,
    info: FloatArray,
    lambda_mod: FloatArray,
) -> tuple[FloatArray, int]:
    """Coordinate descent on the quadratic approximation with an active set."""
    beta = beta.copy()
    n_coef = beta.size
    active = [i for i in range(n_coef) if (beta[i] != 0 or lambda_mod[i] == 0) and info[i, i] != 0]
    in_active = np.zeros(n_coef, dtype=bool)
    in_active[active] = True
    if active:
        beta[~in_active] = 0.0
    soft_terms = info[:, active] @ beta[active] + score

    def approx_objective(act: list[int], b_act: FloatArray) -> float:
        info_a = info[np.ix_(act, act)]
        loglik_approx = -float(np.sum(b_act * (info_a @ b_act))) + float(np.sum(score[act] * b_act))
        return -loglik_approx / wtsum + _penalty(beta, lambda_mod)

    obj = approx_objective(active, beta[active])
    iter_in = 0
    kkt_all = False
    while not kkt_all and iter_in < _MAXITER_IN:
        act = np.array(active, dtype=np.intp)
        info_a = info[np.ix_(act, act)]
        b_act = beta[act].tolist()
        soft_a = soft_terms[act].tolist()
        pen_a = (wtsum * lambda_mod[act]).tolist()
        diag_a = np.diag(info_a).tolist()
        rows = [info_a[i].tolist() for i in range(len(active))]
        size = len(active)
        conv = False
        while not conv and iter_in < _MAXITER_IN:
            iter_in += 1
            for i in range(size):
                row = rows[i]
                total = 0.0
                for j in range(size):
                    if j != i:
                        total += row[j] * b_act[j]
                num = soft_a[i] - total
                shrunk = abs(num) - pen_a[i]
                b_act[i] = math.copysign(shrunk, num) / diag_a[i] if shrunk > 0 else 0.0
            beta[act] = b_act
            obj_old = obj
            obj = approx_objective(active, beta[act])
            dif = abs((obj_old - obj) / (abs(obj_old) + 1e-100))
            conv = dif < _THRESH_IN
        inactive = np.flatnonzero(~in_active)
        kkt_terms = np.abs(soft_terms[inactive] - info[np.ix_(inactive, act)] @ beta[act])
        violated = inactive[~(kkt_terms <= wtsum * lambda_mod[inactive])]
        kkt_all = violated.size == 0
        if not kkt_all:
            iter_in -= 1
            active = active + [int(v) for v in violated]
            in_active[violated] = True
    return beta, iter_in


def _cd_out(
    beta: FloatArray,
    lambda_mod: FloatArray,
    x: FloatArray,
    y_mat: FloatArray,
) -> tuple[FloatArray, float, int, int]:
    n, n_lev = y_mat.shape
    k = n_lev - 1
    wtsum = float(n)

    def probabilities(b: FloatArray) -> FloatArray:
        eta = b[:k][None, :] + (x @ b[k:])[:, None]
        return _probabilities(eta)

    p_mat = probabilities(beta)
    loglik = _loglik(p_mat, y_mat)
    obj = -loglik / wtsum + _penalty(beta, lambda_mod)
    conv = False
    iter_out = 0
    iter_in = 0
    while not conv and iter_out < _MAXITER_OUT:
        iter_out += 1
        score, info = _score_info(x, y_mat, p_mat)
        beta_old = beta
        beta, iter_in = _cd_in(wtsum, beta, score, info, lambda_mod)
        p_mat = probabilities(beta)
        loglik_old = loglik
        obj_old = obj
        loglik = _loglik(p_mat, y_mat)
        obj = -loglik / wtsum + _penalty(beta, lambda_mod)
        nhalf = 0
        while obj > obj_old and nhalf < 10:
            nhalf += 1
            beta = (beta + beta_old) / 2.0
            p_mat = probabilities(beta)
            loglik = _loglik(p_mat, y_mat)
            obj = -loglik / wtsum + _penalty(beta, lambda_mod)
        dif = (obj_old - obj) / (abs(obj_old) + 1e-100)
        conv = dif < _THRESH_OUT
        if not obj <= obj_old:
            beta = beta_old
            loglik = loglik_old
    return beta, loglik, iter_out, iter_in


def ordinalnet(
    x: FloatArray,
    y: NDArray[np.intp],
    n_levels: int,
    penalty_factors: FloatArray,
    lambda_vals: FloatArray,
) -> OrdinalNetFit:
    """Fit the lasso-penalized proportional-odds model along a penalty sequence.

    Parameters
    ----------
    x : ndarray, shape (n, p)
        Design matrix; the columns are centered and scaled to unit variance
        (denominator ``n``) for the fit.
    y : ndarray of int, shape (n,)
        Response categories numbered from 1.
    n_levels : int
        Number of categories.
    penalty_factors : ndarray, shape (p,)
        Penalty factors of the columns (zero for an unpenalized column).
    lambda_vals : ndarray
        Penalty values; they are used in decreasing order.

    Returns
    -------
    OrdinalNetFit
    """
    x = np.asarray(x, dtype=np.float64)
    n, n_var = x.shape
    k = n_levels - 1
    y_mat = np.zeros((n, n_levels))
    y_mat[np.arange(n), np.asarray(y, dtype=np.intp) - 1] = 1.0
    x_means = np.mean(x, axis=0)
    x_sd = np.sqrt(np.sum((x - x_means) ** 2, axis=0) / n)
    x_sd = np.where(x_sd == 0, 1.0, x_sd)
    x_std = (x - x_means) / x_sd
    pen = np.concatenate([np.zeros(k), np.asarray(penalty_factors, dtype=np.float64)])
    y_freq = np.sum(y_mat, axis=0) / n
    with np.errstate(divide="ignore"):
        intercept_start = _Binomial.linkfun(np.cumsum(y_freq[:k]))
    intercept_start = np.minimum(100.0, np.maximum(-100.0, intercept_start))
    beta_start = np.concatenate([intercept_start, np.zeros(n_var)])
    lambdas = np.sort(np.asarray(lambda_vals, dtype=np.float64))[::-1]
    fits: list[tuple[FloatArray, float, int, int]] = []
    llik = -math.inf
    llik_old = math.nan
    for i, lam in enumerate(lambdas):
        if i > 1 and llik_old != llik and abs((llik_old - llik) / llik_old) < _STOP_THRESH:
            fits.append(fits[-1])
            continue
        lambda_mod = np.where(pen == 0, 0.0, lam * pen)
        fit = _cd_out(beta_start, lambda_mod, x_std, y_mat)
        fits.append(fit)
        beta_start = fit[0]
        llik_old = llik
        llik = fit[1]
    beta_hat = np.vstack([f[0] for f in fits])
    slopes = beta_hat[:, k:] / x_sd
    intercepts = beta_hat[:, :k] - (beta_hat[:, k:] @ (x_means / x_sd))[:, None]
    coefs = np.column_stack([intercepts, slopes])
    return OrdinalNetFit(
        coefs=coefs,
        lambda_vals=lambdas,
        loglik=np.array([f[1] for f in fits]),
        n_nonzero=np.sum(coefs != 0, axis=1),
        iter_out=np.array([f[2] for f in fits], dtype=np.intp),
        iter_in=np.array([f[3] for f in fits], dtype=np.intp),
    )
