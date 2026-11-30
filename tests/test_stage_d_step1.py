"""Stage (d): the complete Step 1.

The alternating estimator repeats the taxon fits of stage (b) and the
decomposition of stage (c), so its agreement with R is bounded by the
agreement of the taxon fits.

Tolerances.  Offsets and the changes of the offsets by round: ``1e-6``
absolute (observed ``2e-9``).  Coefficients of the taxon fits: ``1e-6`` plus
``1e-3`` standard errors, because the stopping rule of the optimizer
determines a coefficient up to about ``2e-3`` standard errors (see stage (b);
observed ``8e-8`` absolute for all but two taxa and at most ``6e-5`` absolute,
``3e-5`` standard errors, for coefficients with standard errors of 2 to 3).
Standard errors: ``1e-5`` relative (observed ``4e-6``); the standard error of
a coefficient that the data do not identify (above ``1e3``) is not
numerically determined and is required only to exceed ``1e3`` in both
implementations.
Maximized log-likelihoods of the taxa: ``1e-4`` absolute.  A log-likelihood
changes by about the number of detected samples times the change of the
offsets, so offsets within ``1e-6`` in 80 samples give ``1e-4``; the
differences of the taxon coefficients reach the offsets through the residuals
and accumulate over the rounds (observed ``8e-8`` after two rounds and
``2e-6`` after five).  P values of the taxon fits: ``1e-4`` relative
(observed ``4e-5``).  The detection
regression is a convex problem solved by iteratively reweighted least squares
and agrees to ``1e-8`` (observed ``8e-10``): the P value in relative terms,
and the estimate and its standard error relative to the larger of one and the
absolute value, because the standard error of a taxon detected in one exposure
group only is of order ``1e3`` to ``1e4`` (the fitted probabilities are at the
bounds of the inverse link).  Counts, convergence indicators and the number of
rounds agree exactly.

In the first round the offsets are zero, and a taxon whose detected counts are
all equal has an unbounded likelihood there; its maximized log-likelihood is
excluded from the comparison of that round, in the taxon values and in the
total recorded in the convergence record.

The indicator ``a1_estimable`` agrees exactly for the fitted taxa.  It is
``False`` in Python and missing in R for a taxon that is not fitted.

A taxon whose abundance exposure coefficient is not estimable has a likelihood
that is constant along one direction of the parameter space, and its presence
exposure coefficient is identified by the penalty alone.  Its coefficients are
compared in the metric of the Hessian (``conftest.coefficient_differences``)
at the tolerance of the other taxa, ``1e-3``, and its maximized
log-likelihoods at the tolerance of the other taxa.

The data set with two taxa detected in one exposure group only shows the
limit of this comparison.  The fit of such a taxon stops on the flat region at
a point that changes discontinuously with the offsets: in R, a
change of the offsets of ``1e-8`` moves the presence exposure coefficient of
taxon 13 between ``3e-5`` and ``7e-3`` (standard error 5) and the abundance
exposure coefficient between ``-11.5`` and ``-10.2``, and it decides whether
the inversion of the singular Hessian succeeds, that is, whether the Wald
standard error of the presence exposure coefficient is missing.  The offsets
estimated in R and in Python differ by ``4e-8`` on this data set.  Two
comparisons are therefore made.  With the estimated offsets, the coefficients
of the two taxa are compared at ``1e-2`` in the metric of the Hessian
(observed ``1.5e-3``; the stopping rule bounds the distance at about
``sqrt(2 * 1.5e-8 * 147) = 2e-3``), and the Wald standard error and P value of
their presence exposure coefficient are not compared. Rounding-scale changes
in the estimated offsets produced relative differences up to ``5.24e-5``
in standard errors, so this estimated-offset fixture compares them at
``1e-4`` relative. The corresponding taxon-fit P values differed by up to
``1.41e-4`` relative on Ubuntu and are compared at ``2e-4`` for this fixture.
With the offsets of R supplied
as fixed values, the inputs of the taxon fits are identical and every quantity
is compared at the tolerances above.

The log-likelihood of the common-shift mixture is a sum over the eligible taxa
of terms that depend on their coefficients and standard errors; it is compared
at the tolerance of the other log-likelihoods of this stage, ``1e-4``
(observed ``5e-6``), and the estimated shift, its bound, the null width and
the null proportion at ``1e-6``.
"""

import os
import warnings

import numpy as np
import pytest

from amma.step1 import fit_step1
from conftest import (
    coefficient_differences,
    flag,
    load,
    make_data,
    max_abs_diff,
    max_rel_diff,
    one_group_taxa,
    scalar,
    standard_error_difference,
    unbounded_likelihood_taxa,
)

STANDARD_ERRORS = ("se_a1", "se_delta1")
LOGLIKS = ("loglik_full", "loglik_no_abund", "loglik_no_prev")
PVALUES = ("p_a1", "p_a1_lrt", "p_a1_wald", "p_delta1_wald", "p_delta1_lrt")
DETECTION = ("p_prev_obs", "delta1_obs_hat", "se_delta1_obs")


def compare_step1(
    py,
    ref,
    data,
    label,
    record,
    flat_tolerance=1e-3,
    flat_wald=True,
    *,
    se_rtol=1e-5,
    p_rtol=1e-4,
):
    """Compare a Step-1 fit with R.

    ``flat_tolerance`` is the tolerance of the coefficients of the taxa
    without an estimable abundance exposure coefficient, in the metric of the
    Hessian, and ``flat_wald`` states whether the Wald standard error and P
    value of their presence exposure coefficient are compared.
    """
    tab = dict(ref["table"])
    py_table = {name: np.array(py.table[name]) for name in py.table}
    if not flat_wald:
        rows = py.table["ok"] & ~py.table["a1_estimable"]
        for name in ("se_delta1", "p_delta1_wald"):
            tab[name] = np.where(rows, np.nan, tab[name])
            py_table[name] = np.where(rows, np.nan, py_table[name])
    for name in ("ok", "conv", "prev_obs_conv"):
        assert np.array_equal(py.table[name], np.asarray(tab[name], dtype=bool)), name
    assert np.array_equal(py.table["n_pos"], np.asarray(tab["n_pos"], dtype=int))
    assert list(py.table["reason"]) == list(tab["reason"])
    assert py.table["a1_estimable"].dtype == bool
    assert np.array_equal(py.table["a1_estimable"], flag(tab["a1_estimable"]))
    assert not np.any(py.table["a1_estimable"] & ~py.table["ok"])
    not_estimable = py.table["ok"] & ~py.table["a1_estimable"]
    for name in ("se_a1", "p_a1", "p_a1_lrt", "p_a1_wald"):
        assert np.all(np.isnan(py.table[name][not_estimable])), name
    assert np.all(np.isfinite(py.table["a1_hat"][not_estimable]))
    reference_fits = list(ref["fits"].values())
    pairs = [
        coefficient_differences(ft, rf)
        for ft, rf in zip(py.fits, reference_fits, strict=True)
        if ft.ok and ft.a1_estimable
    ]
    flat = [
        coefficient_differences(ft, rf)
        for ft, rf in zip(py.fits, reference_fits, strict=True)
        if ft.ok and not ft.a1_estimable
    ]
    for index, ft in enumerate(py.fits):
        if ft.ok:
            assert py.table["a1_hat"][index] == ft.alpha[1]
            assert py.table["delta1_hat"][index] == ft.delta[1]
            assert py.table["sigma"][index] == ft.sigma
    worst_se = 0.0
    worst_se_context = ""
    for name in STANDARD_ERRORS:
        for taxon, estimate, reference in zip(tab["taxon"], py_table[name], tab[name], strict=True):
            context = f"{label}: {taxon} {name}: Python={estimate!r}, R={reference!r}"
            try:
                difference = standard_error_difference(
                    estimate, reference, relative_tolerance=se_rtol
                )
            except AssertionError as error:
                raise AssertionError(context) from error
            if difference > worst_se:
                worst_se = difference
                worst_se_context = f"{context}, relative tolerance={se_rtol:g}"
    p_differences = {c: max_rel_diff(py_table[c], tab[c], floor=1e-300) for c in PVALUES}
    worst_p_field = max(p_differences, key=p_differences.get)
    worst = {
        "offsets": max_abs_diff(py.offsets, ref["sample_offset"]),
        "estimates": max(pair[0] for pair in pairs),
        "estimates_se_units": max(pair[1] for pair in pairs),
        "standard_errors_over_tolerance": worst_se,
        "logliks": max(max_abs_diff(py.table[c], tab[c]) for c in LOGLIKS),
        "p_values": p_differences[worst_p_field],
        "detection": max(max_rel_diff(py.table[c], tab[c], floor=1.0) for c in DETECTION[1:]),
        "detection_p": max_rel_diff(py.table["p_prev_obs"], tab["p_prev_obs"], floor=1e-300),
    }
    if flat:
        worst["estimates_not_estimable"] = max(pair[0] for pair in flat)
        worst["estimates_not_estimable_hessian_metric"] = max(pair[1] for pair in flat)
        assert worst["estimates_not_estimable_hessian_metric"] <= flat_tolerance
    diag = ref["iteration_diagnostics"]
    rounds = py.iteration_diagnostics.nrow
    assert rounds == np.asarray(diag["iteration"]).size
    if rounds:
        for name in (
            "iteration",
            "two_way_iterations",
            "n_informative_samples",
            "n_informative_taxa",
            "n_fitted_taxa",
        ):
            assert np.array_equal(py.iteration_diagnostics[name], diag[name].astype(int)), name
        worst["offset_changes"] = max(
            max_abs_diff(py.iteration_diagnostics[c], diag[c])
            for c in ("residual_rmse", "max_offset_change")
        )
        # Per-round, per-taxon maximized log-likelihoods; round 1 starts at
        # offsets equal to zero.
        ref_ll = np.asarray(ref["round_loglik"], dtype=float).T
        py_ll = py.round_loglik.copy()
        excluded = np.zeros_like(py_ll, dtype=bool)
        excluded[0, :] = unbounded_likelihood_taxa(data)
        py_ll[excluded] = np.nan
        ref_ll[excluded] = np.nan
        worst["round_logliks"] = max_abs_diff(py_ll, ref_ll)
        total_py = -np.nansum(py_ll, axis=1)
        total_ref = -np.nansum(ref_ll, axis=1)
        worst["penalized_nll"] = float(np.max(np.abs(total_py - total_ref)))
        unaffected = ~excluded.any(axis=1)
        assert np.allclose(
            py.iteration_diagnostics["penalized_nll"][unaffected],
            diag["penalized_nll"][unaffected],
            rtol=0,
            atol=1e-3,
        )
    for key, value in worst.items():
        record(f"d.{label}.{key}", value)
    assert worst["offsets"] <= 1e-6
    assert worst["estimates_se_units"] <= 1e-3
    assert worst["standard_errors_over_tolerance"] <= 1.0, worst_se_context
    assert worst["logliks"] <= 1e-4
    assert worst["p_values"] <= p_rtol, f"{label}: {worst_p_field}"
    assert worst["detection"] <= 1e-8
    assert worst["detection_p"] <= 1e-8
    if rounds:
        assert worst["offset_changes"] <= 1e-6
        assert worst["round_logliks"] <= 1e-4
        assert worst["penalized_nll"] <= 1e-3
    return worst


def compare_shift(py, ref, label, record):
    """Compare the common-shift correction.

    The mixture is fitted to the taxa whose abundance exposure coefficient has
    a standard error, so a taxon whose coefficient is not estimable is not
    eligible, and the number of eligible taxa agrees exactly.
    """
    sc_py, sc_ref = py.shift_correction, ref["shift_correction"]
    if sc_ref is None:
        assert sc_py is None
        return
    assert sc_py["K"] == int(scalar(sc_ref["K"]))
    assert sc_py["n_eligible"] == int(scalar(sc_ref["n_eligible"]))
    eligible = py.table["ok"] & np.isfinite(py.table["se_a1"]) & (py.table["se_a1"] > 0)
    assert sc_py["n_eligible"] == int(np.sum(eligible))
    assert not np.any(eligible & ~py.table["a1_estimable"])
    assert bool(sc_py["clipped"]) == bool(scalar(sc_ref["clipped"]))
    worst = max(
        abs(sc_py[key] - float(scalar(sc_ref[key]))) for key in ("zeta_hat", "bound", "w0", "pi0")
    )
    d_loglik = max_abs_diff([sc_py["loglik"]], [float(scalar(sc_ref["loglik"]))])
    record(f"d.{label}.shift_correction", worst)
    record(f"d.{label}.shift_correction_loglik", d_loglik)
    assert worst <= 1e-6
    assert d_loglik <= 1e-4
    for key in ("zeta_hat", "w0", "pi0"):
        assert abs(sc_py["prevalence"][key] - float(scalar(sc_ref["prevalence"][key]))) <= 1e-6


def test_two_rounds(step1_main, record_agreement):
    ref = load("step1")["main"]
    data = make_data("main")
    compare_step1(step1_main, ref, data, "two_rounds", record_agreement)
    compare_shift(step1_main, ref, "two_rounds", record_agreement)
    conv = step1_main.convergence
    assert conv["rule"] == "fixed" and conv["iterations"] == 2 and conv["converged"] is None
    assert abs(conv["last_change"] - float(scalar(ref["convergence"]["last_change"]))) <= 1e-6
    assert step1_main.offset_source == "amma"
    assert abs(np.mean(step1_main.offsets)) <= 1e-12


def test_two_rounds_with_taxa_detected_in_one_exposure_group(step1_one_group, record_agreement):
    """Taxa without an estimable abundance exposure coefficient in the alternating estimator."""
    ref = load("step1")["one_group"]
    data = make_data("one_group")
    py = step1_one_group
    compare_step1(
        py,
        ref,
        data,
        "one_group",
        record_agreement,
        flat_tolerance=1e-2,
        flat_wald=False,
        se_rtol=1e-4,
        p_rtol=2e-4,
    )
    compare_shift(py, ref, "one_group", record_agreement)
    index = np.array(sorted(one_group_taxa().values())) - 1
    assert np.all(py.table["ok"][index]) and not np.any(py.table["a1_estimable"][index])
    assert np.all(np.isfinite(py.table["p_prev_obs"][index]))
    # The taxa without a standard error are not eligible for the common-shift mixture.
    assert py.shift_correction["n_eligible"] == int(np.sum(py.table["ok"])) - index.size


def test_supplied_offsets_with_taxa_detected_in_one_exposure_group(
    step1_one_group_supplied, record_agreement
):
    """The taxon fits at the offsets of R: identical inputs."""
    fx = load("step1")
    py = step1_one_group_supplied
    compare_step1(
        py, fx["one_group_supplied"], make_data("one_group"), "one_group_supplied", record_agreement
    )
    assert py.offset_source == "supplied" and py.iteration_diagnostics.nrow == 0
    index = np.array(sorted(one_group_taxa().values())) - 1
    assert np.all(py.table["ok"][index]) and not np.any(py.table["a1_estimable"][index])


def test_one_round_without_shift_correction_warns(record_agreement):
    ref = load("step1")["one"]
    data = make_data("small")
    with pytest.warns(UserWarning, match="above the tolerance"):
        py = fit_step1(
            data, shift_correction_applied=False, rounds="convergence", tol=1e-8, max_rounds=1
        )
    assert len(load("step1")["warned_one"]) == 1
    compare_step1(py, ref, data, "one_round", record_agreement)
    assert py.shift_correction is None and ref["shift_correction"] is None
    conv = py.convergence
    assert conv["rule"] == "convergence" and conv["converged"] is False
    assert conv["iterations"] == 1 and conv["max_iterations"] == 1


def test_convergence_rule(record_agreement):
    ref = load("step1")["conv"]
    data = make_data("small")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        py = fit_step1(data, rounds="convergence", tol=0.05)
    compare_step1(py, ref, data, "convergence", record_agreement)
    compare_shift(py, ref, "convergence", record_agreement)
    conv = py.convergence
    assert conv["converged"] is True and bool(scalar(ref["convergence"]["converged"]))
    assert conv["iterations"] == int(scalar(ref["convergence"]["iterations"]))
    assert conv["max_iterations"] == 50 and conv["tolerance"] == 0.05
    changes = py.iteration_diagnostics["max_offset_change"]
    assert changes[-1] < 0.05 and np.all(changes[:-1] >= 0.05)
    assert abs(conv["last_change"] - changes[-1]) <= 1e-12


@pytest.mark.skipif(not os.environ.get("AMMA_RUN_SLOW"), reason="set AMMA_RUN_SLOW=1 to run")
def test_convergence_rule_default_tolerance(record_agreement):
    ref = load("step1")["conv_default"]
    data = make_data("small")
    py = fit_step1(data, rounds="convergence")
    compare_step1(py, ref, data, "convergence_default", record_agreement)
    compare_shift(py, ref, "convergence_default", record_agreement)
    assert py.convergence["iterations"] == int(scalar(ref["convergence"]["iterations"]))
    assert py.convergence["tolerance"] == 1e-3


def test_supplied_offsets(record_agreement):
    fx = load("step1")
    data = make_data("small")
    py = fit_step1(data, offsets=fx["supplied_values"])
    compare_step1(py, fx["supplied"], data, "supplied", record_agreement)
    assert py.offset_source == "supplied"
    assert py.iteration_diagnostics.nrow == 0
    assert py.shift_correction is not None and py.shift_correction["applied"] is False
    with pytest.raises(ValueError):
        fit_step1(data, offsets=fx["supplied_values"][:-1])


def test_supplied_offsets_with_latent_presence_test(record_agreement):
    fx = load("step1")
    data = make_data("small")
    py = fit_step1(data, offsets=fx["latent_values"], latent_presence_test=True)
    compare_step1(py, fx["latent"], data, "latent", record_agreement)
    assert np.any(np.isfinite(py.table["p_delta1_lrt"]))


def test_argument_validation():
    data = make_data("small")
    with pytest.raises(ValueError):
        fit_step1(data, rounds=0)
    with pytest.raises(ValueError):
        fit_step1(data, rounds="until_done")
    with pytest.raises(ValueError):
        fit_step1(data, rounds="convergence", tol=0.0)
