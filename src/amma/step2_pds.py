"""Step 2, optional: the adjustment set by post-double selection.

With ``adjustment="pds"`` the outcome model of Step 2 is fitted on the design
``S u N``, where ``S`` is the tested family and ``N`` a set of adjustment
columns that are not tested and not reported.  ``N`` is the union of

- ``N_pair``, the other part of every tested taxon whose other part is not
  itself tested, and
- ``N_sel``, the candidates chosen by post-double selection (Belloni,
  Chernozhukov and Hansen, 2014) from a candidate pool that is fixed before
  the outcome is read.

The adjustment set is defined for the identity link (continuous outcome).

**Candidate pool.**  Every (taxon, part) pair of a taxon whose Step-1 fit
succeeded, except the pairs of ``S`` and ``N_pair`` and the pairs whose
reconstructed column is constant or degenerate (standard deviation below
0.01 times the standard deviation of the draws of the column under the
Step-1 model).

**Selections.**  The design ``W = S u N_pair u C_0`` is reconstructed as the
tested family is.  Every usable column of ``W`` is centered and scaled to
unit sample variance, and the intercept, the exposure and the covariates are
removed from the outcome and from every column by least squares.  On the
residualized design, the outcome is regressed on every column of ``W``
(outcome selection) and each usable tested column on the other columns of
``W`` (mediator selections) by the lasso.  The candidates with a nonzero
coefficient are the selection of a fit, ranked by their first entry on the
lasso path.

**Penalty.**  ``"formula"``: the fit minimizes ``(1/n) sum (a - x'b)^2 +
(lambda/n) ||b||_1`` with ``lambda = 2 c sqrt(n) sigma Phi^{-1}(1 - gamma /
(2p))``, ``c = 1.1``, ``gamma = 0.1 / log(n)``, ``p`` the number of
penalized columns, and ``sigma`` the residual standard deviation, iterated
between the fit and its residuals until the relative change is below
``1e-6`` (at most 100 iterations).  ``"cv_min"``: the penalty that minimizes
the cross-validated error on the folds of Step 2.

**Cap.**  When the union of the selections has more than 32 candidates, the
candidates are taken in rounds, the r-th ranked candidate of every selection
in round r (the outcome selection first, then the tested pairs in the order
of the tested family), until 32 distinct candidates are kept.

**Constant and duplicate columns**, on the final design ``S u N``: (1) an
adjustment column is removed when it is constant, degenerate, or a duplicate
(absolute correlation 1 within ``1e-10``) of a tested column or of an
earlier adjustment column that is kept; (2) a tested column that is constant
or duplicates another tested column is not identified; (3) when the design
has fewer columns than samples, a tested column that is an exact linear
combination of the other columns is not identified.  Step 3 uses an
outcome-side P value of one for an unidentified pair and includes it in the
Benjamini-Hochberg adjustment if it passes the exposure-side gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._glmnet import GlmnetError, cv_glmnet, glmnet
from ._linalg import qr_decompose, qr_resid
from ._rmath import r_mean, r_sd
from ._table import Table
from .data import AmmaData
from .step1 import Step1Fit
from .step2 import Bundle, build_bundle

FloatArray = NDArray[np.float64]

_PARTS = ("abundance", "prevalence")


@dataclass
class Pairs:
    """An ordered list of (taxon, part) pairs."""

    j: NDArray[np.intp]
    part: np.ndarray

    @property
    def size(self) -> int:
        return int(self.j.size)

    def keys(self) -> list[tuple[int, str]]:
        return [(int(a), str(b)) for a, b in zip(self.j, self.part)]

    def take(self, idx: Any) -> Pairs:
        idx = np.asarray(idx, dtype=np.intp) if not isinstance(idx, np.ndarray) else idx
        return Pairs(self.j[idx].astype(np.intp), self.part[idx])

    @staticmethod
    def concat(*items: Pairs) -> Pairs:
        j = np.concatenate([p.j for p in items]).astype(np.intp) if items else np.zeros(0, np.intp)
        part = np.concatenate([p.part for p in items]) if items else np.zeros(0, dtype=object)
        return Pairs(j, part.astype(object))


def _pairs(j: Any, part: Any) -> Pairs:
    return Pairs(np.asarray(j, dtype=np.intp).reshape(-1), np.asarray(part, dtype=object))


def family_pairs(family: dict[str, NDArray[np.intp]]) -> Pairs:
    """The tested family: the abundance part, then the prevalence part."""
    a = np.asarray(family["abundance"], dtype=np.intp)
    p = np.asarray(family["prevalence"], dtype=np.intp)
    return _pairs(np.concatenate([a, p]), ["abundance"] * a.size + ["prevalence"] * p.size)


def pair_set(family: dict[str, NDArray[np.intp]]) -> Pairs:
    """``N_pair``: the other part of every tested taxon whose other part is not tested."""
    a_set = set(int(v) for v in family["abundance"])
    p_set = set(int(v) for v in family["prevalence"])
    a = sorted(p_set - a_set)
    p = sorted(a_set - p_set)
    return _pairs(a + p, ["abundance"] * len(a) + ["prevalence"] * len(p))


def build(data: AmmaData, step1: Step1Fit, pairs: Pairs) -> Bundle:
    """Reconstructed columns of an ordered list of pairs."""
    keys = pairs.keys()
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicated (taxon, part) pair.")
    return build_bundle(data, step1, pairs.j.astype(np.intp), pairs.part)


def column_status(m: FloatArray, omega: FloatArray, degenerate_ratio: float = 0.01) -> np.ndarray:
    """``"constant"``, ``"degenerate"`` or ``"ok"`` for every reconstructed column."""
    out = []
    for k in range(m.shape[1]):
        sd_k = r_sd(m[:, k])
        if not math.isfinite(sd_k) or sd_k <= 1e-10:
            out.append("constant")
            continue
        draw_sd = math.sqrt(max(sd_k**2, 0.0) + max(r_mean(omega[:, k]), 0.0))
        if math.isfinite(draw_sd) and draw_sd > 0 and sd_k < degenerate_ratio * draw_sd:
            out.append("degenerate")
            continue
        out.append("ok")
    return np.array(out, dtype=object)


def partial_out(m: FloatArray, d: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray, int]:
    """Scaled columns and the outcome, residualized on ``(1, exposure, covariates)``."""
    m = np.asarray(m, dtype=np.float64)
    n = m.shape[0]
    centered = m - np.array([r_mean(m[:, k]) for k in range(m.shape[1])])[None, :]
    sds = np.sqrt(np.sum(centered**2, axis=0) / max(n - 1, 1))
    ms = centered / sds[None, :]
    b = np.column_stack([np.ones(n), d])
    qb = qr_decompose(b)
    x = qr_resid(qb, ms) if ms.shape[1] else np.zeros((n, 0))
    a = qr_resid(qb, np.asarray(y, dtype=np.float64))
    return np.asarray(x), np.asarray(a), qb.rank


def entry_order(path: FloatArray) -> NDArray[np.intp]:
    """Columns selected at the last penalty, ordered by their first entry on the path."""
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] == 0:
        return np.zeros(0, dtype=np.intp)
    sel = np.flatnonzero(path[:, -1] != 0)
    if sel.size == 0:
        return sel.astype(np.intp)
    first = np.array([int(np.flatnonzero(path[k] != 0)[0]) for k in sel])
    size = np.abs(path[sel, first])
    order = np.lexsort((sel, -size, first))
    return sel[order].astype(np.intp)


@dataclass
class LassoSelection:
    """One lasso fit of the selection step."""

    selected: NDArray[np.intp]
    beta: FloatArray
    sigma: float
    lambda_glmnet: float
    lambda_: float
    iterations: int | None
    converged: bool


def lasso_formula(
    x: FloatArray,
    a: FloatArray,
    df: int,
    c0: float = 1.1,
    gamma: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    nlambda: int = 100,
) -> LassoSelection:
    """Lasso at the formula penalty with the iterated residual standard deviation."""
    from scipy.special import ndtri

    n, p = x.shape
    if gamma is None:
        gamma = 0.1 / math.log(n)
    q = float(ndtri(1.0 - gamma / (2 * p)))
    lam_max = float(np.max(np.abs(x.T @ a))) / n

    def fit_at(sig: float) -> tuple[FloatArray, FloatArray, float]:
        lam_g = 2 * c0 * math.sqrt(n) * sig * q / (2 * n)
        if not math.isfinite(lam_g) or lam_g >= lam_max:
            return np.zeros(p), np.zeros((p, 1)), lam_g
        grid = np.exp(np.linspace(math.log(lam_max), math.log(lam_g), nlambda))
        f = glmnet(x, a, lambda_=grid, standardize=False, intercept=False, thresh=1e-10)
        path = np.asarray(f.beta, dtype=np.float64)
        if path.shape[1] < nlambda:
            g = glmnet(x, a, lambda_=lam_g, standardize=False, intercept=False, thresh=1e-10)
            path = np.column_stack([path, g.beta[:, 0]])
        return path[:, -1].copy(), path, lam_g

    denom = max(n - df, 1)
    sig = math.sqrt(float(np.sum(a**2)) / denom)
    converged = False
    it = 0
    while True:
        it += 1
        beta, path, lam_g = fit_at(sig)
        e = a - x @ beta
        sig_new = math.sqrt(float(np.sum(e**2)) / denom)
        if abs(sig_new - sig) <= tol * max(sig, np.finfo(float).eps):
            converged = True
            break
        if it >= max_iter:
            break
        sig = sig_new
    return LassoSelection(entry_order(path), beta, sig, lam_g, lam_g * 2 * n, it, converged)


def lasso_cv(x: FloatArray, a: FloatArray, foldid: NDArray[np.intp]) -> LassoSelection:
    """Lasso at the cross-validation minimum on the folds of Step 2."""
    try:
        cvf = cv_glmnet(x, a, foldid, standardize=False, intercept=False)
    except GlmnetError:
        return LassoSelection(
            np.zeros(0, np.intp), np.zeros(x.shape[1]), math.nan, math.nan, math.nan, None, False
        )
    idx = cvf.index_min
    path = np.asarray(cvf.glmnet_fit.beta[:, : idx + 1], dtype=np.float64)
    return LassoSelection(
        entry_order(path),
        path[:, idx].copy(),
        math.nan,
        cvf.lambda_min,
        cvf.lambda_min * 2 * x.shape[0],
        None,
        True,
    )


def cap(ranked: list[NDArray[np.intp]], kmax: int) -> dict[str, Any]:
    """Candidates kept by the cap, taken in rounds over the ranked selections."""
    kmax = int(kmax)
    union: list[int] = []
    for lst in ranked:
        for v in lst:
            if int(v) not in union:
                union.append(int(v))
    keep: list[int] = []
    r = 0
    longest = max((len(lst) for lst in ranked), default=0)
    while r < longest and len(keep) < min(kmax, len(union)):
        for lst in ranked:
            if len(lst) > r and int(lst[r]) not in keep:
                keep.append(int(lst[r]))
                if len(keep) >= kmax:
                    break
        r += 1
    return {
        "keep": keep,
        "union": union,
        "binds": len(union) > kmax,
        "removed": [v for v in union if v not in keep],
    }


def _duplicates(u: FloatArray, v: FloatArray, tol: float = 1e-10) -> bool:
    su = r_sd(u)
    sv = r_sd(v)
    if not math.isfinite(su) or not math.isfinite(sv) or su <= 1e-10 or sv <= 1e-10:
        return False
    du = u - r_mean(u)
    dv = v - r_mean(v)
    corr = float(np.sum(du * dv)) / math.sqrt(float(np.sum(du * du)) * float(np.sum(dv * dv)))
    return abs(corr) >= 1 - tol


def rules(
    m: FloatArray, omega: FloatArray, d: FloatArray, n_tested: int, degenerate_ratio: float = 0.01
) -> dict[str, Any]:
    """Constant and duplicate columns of the final design (see the module docstring)."""
    m = np.asarray(m, dtype=np.float64)
    n = m.shape[0]
    n_adj = m.shape[1] - n_tested
    st = column_status(m, omega, degenerate_ratio)
    keep = np.ones(n_adj, dtype=bool)
    reason = np.array([None] * n_adj, dtype=object)
    for r in range(n_adj):
        col = n_tested + r
        if st[col] != "ok":
            keep[r] = False
            reason[r] = st[col]
            continue
        kept = list(range(n_tested)) + [n_tested + i for i in np.flatnonzero(keep[:r])]
        if any(_duplicates(m[:, col], m[:, k]) for k in kept):
            keep[r] = False
            reason[r] = "duplicate"
    st_t = st[:n_tested]
    status = np.array(
        [
            "not_identified_constant"
            if s == "constant"
            else "degenerate"
            if s == "degenerate"
            else "ok"
            for s in st_t
        ],
        dtype=object,
    )
    candidates = np.flatnonzero(status == "ok")
    for k in candidates:
        others = [c for c in candidates if c != k]
        if any(_duplicates(m[:, k], m[:, c]) for c in others):
            status[k] = "not_identified_duplicate"
    cols = list(range(n_tested)) + [n_tested + i for i in np.flatnonzero(keep)]
    d = np.asarray(d, dtype=np.float64).reshape(n, -1)
    xf = np.column_stack([np.ones(n), d, m[:, cols]])
    if xf.shape[1] < n:
        qf = qr_decompose(xf)
        if qf.rank < xf.shape[1]:
            pd1 = 1 + d.shape[1]
            for k in np.flatnonzero(status == "ok"):
                xk = xf[:, pd1 + k]
                rest = np.delete(xf, pd1 + k, axis=1)
                rk = qr_resid(qr_decompose(rest), xk)
                if float(np.sum(rk**2)) <= 1e-10 * float(np.sum((xk - r_mean(xk)) ** 2)):
                    status[k] = "not_identified_dependent"
    return {"keep": keep, "reason": reason, "status": status}


@dataclass
class AdjustmentSet:
    """The adjustment set of Step 2 and the outcome design ``S u N``.

    Attributes
    ----------
    bundle : Bundle
        The design ``S u N``: the tested columns first, in the order of the
        tested family, then the adjustment columns that are kept.
    tested : ndarray of bool
        ``True`` for the columns of ``S``.
    status : ndarray of str
        Per tested pair: ``"ok"``, ``"degenerate"``, ``"not_identified_constant"``,
        ``"not_identified_duplicate"`` or ``"not_identified_dependent"``.
    adjustment : Table
        The adjustment pairs (``j``, ``part``), their ``source`` (``"pair"``
        or ``"selected"``), whether they are ``kept``, and the ``reason`` of a
        removal.
    removed_by_cap : Table
        Selected candidates removed by the cap.
    summary : dict
        Counts and diagnostics of the selection.
    selections : list of LassoSelection
        The lasso fits of the selection step (outcome selection first).
    """

    bundle: Bundle
    tested: NDArray[np.bool_]
    status: np.ndarray
    adjustment: Table
    removed_by_cap: Table
    summary: dict[str, Any]
    selections: list[LassoSelection]


def pds_adjustment(
    data: AmmaData,
    step1: Step1Fit,
    family: dict[str, NDArray[np.intp]],
    penalty: str = "formula",
    kmax: int = 32,
    foldid: NDArray[np.intp] | None = None,
    degenerate_ratio: float = 0.01,
    mode: str = "pds",
) -> AdjustmentSet:
    """The adjustment set by post-double selection and the design ``S u N``.

    Parameters
    ----------
    data : AmmaData
        The data.
    step1 : Step1Fit
        The Step-1 fit.
    family : dict
        The tested family (sorted one-based taxon indices per part).
    penalty : {"formula", "cv_min"}
        Penalty of the lasso fits of the selection step.
    kmax : int
        Largest number of selected candidates.
    foldid : ndarray of int, optional
        Fold assignment of Step 2 (required for ``penalty="cv_min"``).
    degenerate_ratio : float
        Threshold of the rule for degenerate columns.
    mode : {"pds", "pair"}
        ``"pair"`` uses ``N_pair`` only.

    Returns
    -------
    AdjustmentSet
    """
    if penalty not in ("formula", "cv_min"):
        raise ValueError('`pds_penalty` must be "formula" or "cv_min".')
    s_pairs = family_pairs(family)
    n_pair = pair_set(family)
    n_s = s_pairs.size
    selections: list[LassoSelection] = []
    diag: dict[str, Any] = {
        "pool": None,
        "pool_excluded": None,
        "wide": None,
        "n_selections": None,
        "outcome_selected": None,
        "mediator_selected_mean": math.nan,
        "union": None,
        "cap_binds": None,
        "cap_removed": None,
        "outcome_sigma": math.nan,
        "outcome_lambda": math.nan,
        "nonconverged_sigma": None,
    }
    n_sel = _pairs([], [])
    removed = _pairs([], [])
    if mode == "pds":
        ok = np.asarray(step1.table["ok"], dtype=bool)
        ok_taxa = np.sort(np.asarray(step1.table["j"], dtype=np.intp)[ok])
        pool = _pairs(
            np.concatenate([ok_taxa, ok_taxa]),
            ["abundance"] * ok_taxa.size + ["prevalence"] * ok_taxa.size,
        )
        taken = set(s_pairs.keys()) | set(n_pair.keys())
        c0 = pool.take([i for i, key in enumerate(pool.keys()) if key not in taken])
        w = Pairs.concat(s_pairs, n_pair, c0)
        wb = build(data, step1, w)
        st = column_status(wb.m, wb.omega, degenerate_ratio)
        role = np.array(
            ["tested"] * n_s + ["pair"] * n_pair.size + ["candidate"] * c0.size, dtype=object
        )
        use = st == "ok"
        diag["pool"] = int(np.sum((role == "candidate") & use))
        diag["pool_excluded"] = int(np.sum((role == "candidate") & ~use))
        diag["wide"] = int(np.sum(use))
        x, a, rank_b = partial_out(wb.m[:, use], wb.d, wb.y)
        w_idx = np.flatnonzero(use)
        is_cand = role[w_idx] == "candidate"
        if penalty == "cv_min" and foldid is None:
            raise ValueError("`foldid` is required for the cross-validated penalty.")

        def lasso(xx: FloatArray, aa: FloatArray) -> LassoSelection:
            if penalty == "formula":
                return lasso_formula(xx, aa, df=rank_b)
            assert foldid is not None
            return lasso_cv(xx, aa, foldid)

        ranked: list[NDArray[np.intp]] = []
        sigma_ok: list[bool] = []
        fy = lasso(x, a)
        selections.append(fy)
        ranked.append(w_idx[fy.selected[is_cand[fy.selected]]])
        sigma_ok.append(fy.converged)
        diag["outcome_selected"] = int(ranked[0].size)
        diag["outcome_sigma"] = fy.sigma
        diag["outcome_lambda"] = fy.lambda_
        tested_cols = np.flatnonzero(role[w_idx] == "tested")
        med_sizes: list[int] = []
        for t in tested_cols:
            others = np.array([i for i in range(w_idx.size) if i != t], dtype=np.intp)
            ft = lasso(x[:, others], x[:, t])
            selections.append(ft)
            chosen = others[ft.selected]
            chosen = chosen[is_cand[chosen]]
            ranked.append(w_idx[chosen])
            med_sizes.append(int(chosen.size))
            sigma_ok.append(ft.converged)
        diag["n_selections"] = len(ranked)
        diag["mediator_selected_mean"] = float(np.mean(med_sizes)) if med_sizes else math.nan
        diag["nonconverged_sigma"] = (
            int(np.sum(~np.asarray(sigma_ok))) if penalty == "formula" else None
        )
        capped = cap(ranked, kmax)
        diag["union"] = len(capped["union"])
        diag["cap_binds"] = bool(capped["binds"])
        diag["cap_removed"] = len(capped["removed"])
        n_sel = w.take(capped["keep"])
        removed = w.take(capped["removed"])

    adj = Pairs.concat(n_pair, n_sel)
    source = np.array(["pair"] * n_pair.size + ["selected"] * n_sel.size, dtype=object)
    fb = build(data, step1, Pairs.concat(s_pairs, adj))
    res = rules(fb.m, fb.omega, fb.d, n_s, degenerate_ratio)
    keep = res["keep"]
    reason = res["reason"]
    status = res["status"]
    final = Pairs.concat(s_pairs, adj.take(np.flatnonzero(keep)))
    bundle = fb if bool(np.all(keep)) else build(data, step1, final)
    adjustment = Table(
        {"j": adj.j, "part": adj.part, "source": source, "kept": keep, "reason": reason}
    )
    summary = {
        "mode": mode,
        "penalty": penalty if mode == "pds" else None,
        "kmax": int(kmax) if mode == "pds" else None,
        "n_tested": n_s,
        "n_pair": n_pair.size,
        "n_pair_kept": int(np.sum(keep & (source == "pair"))),
        "n_selected": n_sel.size,
        "n_selected_kept": int(np.sum(keep & (source == "selected"))),
        "n_removed_constant": int(np.sum(reason == "constant")),
        "n_removed_degenerate": int(np.sum(reason == "degenerate")),
        "n_removed_duplicate": int(np.sum(reason == "duplicate")),
        "n_not_identified": int(sum(str(s).startswith("not_identified") for s in status)),
        "n_tested_degenerate": int(np.sum(status == "degenerate")),
        **diag,
    }
    tested = np.concatenate([np.ones(n_s, dtype=bool), np.zeros(int(np.sum(keep)), dtype=bool)])
    return AdjustmentSet(
        bundle=bundle,
        tested=tested,
        status=status,
        adjustment=adjustment,
        removed_by_cap=Table({"j": removed.j, "part": removed.part}),
        summary=summary,
        selections=selections,
    )
