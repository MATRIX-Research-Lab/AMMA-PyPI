"""Stage (i): the adjustment set by post-double selection (continuous outcome).

The adjustment set is compared with the values computed with the R package
AMMA in two ways.

*The selection on its own.*  With the Step-1 quantities and the fold
assignment of R, the wide design, its residualized columns and outcome, every
lasso fit of the selection step (selected columns in their order of entry,
coefficients, iterated residual standard deviation, penalty and number of
iterations), the cap, and the rules for constant, degenerate, duplicate and
dependent columns.  The lasso solver follows glmnet step by step, so the
difference is rounding error: values ``1e-9`` absolute, selections, orders and
decisions equal.

*The procedure with the adjustment set.*  The outcome-side results of the
tested pairs on the design ``S u N`` at the tolerances of stage (f):
estimates ``1e-9`` absolute and P values ``1e-9`` relative from the Step-1
quantities of R; ``1e-5`` absolute and ``1e-4`` relative with Step 1
computed in Python.  The adjustment pairs, their sources and the decisions
of the rules are identical, and so are the tested family, the retained pairs
and the reported pairs.
"""

from functools import cache

import numpy as np
import pytest

from amma import rcompat
from amma.procedure import _fit
from amma.step2_pds import cap, entry_order, family_pairs, pair_set, rules
from conftest import load, make_data, max_abs_diff, max_rel_diff, scalar, step1_from_fixture
from test_stage_fg_step2_step3 import compare_fit

FITS = {
    "formula": {},
    "cv_min": {"pds_penalty": "cv_min"},
    "cv_cap8": {"pds_penalty": "cv_min", "pds_max": 8},
}


def _seed():
    return int(scalar(load("step2")["seed"]))


@cache
def _step1(which):
    return step1_from_fixture(load("step1")[which])


def _run(which, step1, seed, **kwargs):
    data = make_data(which, "gaussian")
    return _fit(
        data.counts,
        data.exposure,
        data.response,
        "gaussian",
        data.covariates,
        seed=seed,
        step1=step1,
        foldid=rcompat.r_foldid(data.n, 10, seed),
        adjustment="pds",
        taxon_names=data.taxon_names,
        **kwargs,
    )


@cache
def fit_main(name):
    return _run("main", _step1("main"), _seed(), **FITS[name])


def compare_adjustment(res, ref):
    adj = res.adjustment
    assert list(res.table["identification"]) == list(ref["identification"])
    nuis = ref["nuisance"]
    assert np.array_equal(adj.adjustment["j"], np.asarray(nuis["j"], dtype=int))
    assert list(adj.adjustment["part"]) == list(nuis["channel"])
    source = ["selected" if s == "sel" else s for s in nuis["source"]]
    assert list(adj.adjustment["source"]) == source
    assert np.array_equal(adj.adjustment["kept"], np.asarray(nuis["kept"], dtype=bool))
    assert list(adj.adjustment["reason"]) == list(nuis["reason"])
    removed = ref["removed_by_cap"]
    assert np.array_equal(adj.removed_by_cap["j"], np.asarray(removed["j"], dtype=int))
    if adj.removed_by_cap.nrow:
        assert list(adj.removed_by_cap["part"]) == list(removed["channel"])
    summary = ref["summary"]
    names = {"n_sel": "n_selected", "n_sel_kept": "n_selected_kept"}
    for key, values in summary.items():
        if key in ("mode", "penalty"):
            assert adj.summary[key] == scalar(values), key
            continue
        expected = float(scalar(values)) if not isinstance(scalar(values), str) else None
        got = adj.summary[names.get(key, key)]
        if expected is None or np.isnan(expected):
            assert got is None or (isinstance(got, float) and np.isnan(got)), key
        elif key in ("outcome_sigma", "outcome_lambda", "mediator_selected_mean"):
            assert got == pytest.approx(expected, rel=1e-9, abs=1e-12), key
        else:
            assert float(got) == expected, key
    assert np.array_equal(
        res.adjustment.tested,
        np.r_[np.ones(res.table.nrow, bool), np.zeros(int(np.sum(nuis["kept"])), bool)],
    )


@pytest.mark.parametrize("name", sorted(FITS))
def test_procedure_with_adjustment_set(name, record_agreement):
    res = fit_main(name)
    ref = load("pds")[name]
    worst = compare_fit(res, ref, tol=1e-9, p_tol=1e-9)
    compare_adjustment(res, ref)
    for key, value in worst.items():
        record_agreement(f"i.{name}.{key}", value)


def test_adjustment_set_one_group():
    """A data set with taxa detected in one exposure group only, at the offsets of R."""
    offsets = load("step1")["one_group"]["sample_offset"]
    res = _run("one_group", _step1("one_group_supplied"), _seed(), offsets=offsets)
    ref = load("pds")["one_group"]
    compare_fit(res, ref, tol=1e-9, p_tol=1e-9)
    compare_adjustment(res, ref)


def test_adjustment_set_small_data():
    fx = load("pds")
    seed = int(scalar(fx["small_seed"]))
    res = _run("small", _step1("one"), seed, null_scale="mad")
    compare_fit(res, fx["small"], tol=1e-9, p_tol=1e-9)
    compare_adjustment(res, fx["small"])


@pytest.mark.parametrize("penalty", ["formula", "cv_min"])
def test_selection_step(penalty, record_agreement):
    from amma.step2_pds import build, column_status, lasso_cv, lasso_formula, partial_out

    sel = load("pds")[f"selection_{penalty}"]
    data = make_data("main", "gaussian")
    step1 = _step1("main")
    res = fit_main("formula" if penalty == "formula" else "cv_min")
    fam = res.family
    s_pairs = family_pairs(fam)
    n_pair = pair_set(fam)
    w = sel["W"]
    from amma.step2_pds import Pairs

    wide = Pairs(np.asarray(w["j"], dtype=np.intp), np.asarray(w["channel"], dtype=object))
    assert wide.keys()[: s_pairs.size + n_pair.size] == s_pairs.keys() + n_pair.keys()
    wb = build(data, step1, wide)
    worst = max_abs_diff(wb.m, sel["M"])
    status = column_status(wb.m, wb.omega)
    assert list(status) == list(sel["status"])
    x, a, rank_b = partial_out(wb.m[:, status == "ok"], wb.d, wb.y)
    assert rank_b == int(scalar(sel["rank_B"]))
    worst = max(worst, max_abs_diff(x, sel["x"]), max_abs_diff(a, sel["a"]))
    foldid = rcompat.r_foldid(data.n, 10, _seed())
    role_tested = np.flatnonzero((np.arange(status.size) < s_pairs.size)[status == "ok"])
    fits = [(x, a)] + [(np.delete(x, t, axis=1), x[:, t]) for t in role_tested]
    assert len(fits) == len(sel["fits"])
    for (xx, aa), ref in zip(fits, sel["fits"]):
        if penalty == "formula":
            f = lasso_formula(xx, aa, df=rank_b)
            assert f.iterations == int(scalar(ref["iterations"]))
            assert f.converged == bool(scalar(ref["converged"]))
            assert f.sigma == pytest.approx(float(scalar(ref["sigma"])), rel=1e-12)
        else:
            f = lasso_cv(xx, aa, foldid)
        assert np.array_equal(f.selected + 1, np.asarray(ref["selected"], dtype=int))
        worst = max(worst, max_abs_diff(f.beta, ref["beta"]))
        assert f.lambda_ == pytest.approx(float(scalar(ref["lambda"])), rel=1e-12)
    assert worst <= 1e-9
    record_agreement(f"i.selection_{penalty}", worst)


def test_cap_entry_order_and_rules():
    fx = load("pds")
    ranked = [np.asarray(r, dtype=int) for r in fx["cap"]["ranked"]]
    for kmax, keep in zip(fx["cap"]["kmax"], fx["cap"]["keep"]):
        assert cap(ranked, int(kmax))["keep"] == [int(v) for v in np.atleast_1d(keep)]
    entry = fx["entry"]
    assert np.array_equal(entry_order(entry["path"]) + 1, np.asarray(entry["order"], dtype=int))
    case = fx["rules"]
    got = rules(case["M"], case["omega"], case["D"], int(scalar(case["nS"])))
    ref = case["result"]
    assert np.array_equal(got["keep"], np.asarray(ref["keep"], dtype=bool))
    assert list(got["reason"]) == list(ref["reason"])
    assert list(got["status"]) == list(ref["status"])


def test_complete_procedure_with_adjustment_set(step1_main, record_agreement):
    """Step 1 computed in Python, at the tolerances of the complete procedure."""
    res = _run("main", step1_main, _seed())
    ref = load("pds")["formula"]
    worst = compare_fit(res, ref, tol=1e-5, p_tol=1e-4)
    compare_adjustment(res, ref)
    record_agreement("complete.pds.estimates", worst["estimates"])
    record_agreement("complete.pds.p", worst["p"])
    assert max_rel_diff(res.table["p"], ref["table"]["p"], floor=1e-300) <= 1e-4
