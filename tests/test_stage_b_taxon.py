"""Stage (b): the fit of a single taxon.

The optimizer is a transcription of R's BFGS routine, and the test of the
optimizer checks that the sequence of iterates is the same: the number of
gradient evaluations (one per iteration) agrees with R for every starting
value.  The number of function evaluations differs by a few in about one run
in four, always in the final line search, where the acceptance test compares
objective values that agree to the last bits; the stopping point then moves
within the region in which the objective is constant to rounding error.

Tolerances.  ``optim`` stops when the objective changes by less than
``1.5e-8`` in relative terms, so a coefficient is determined by the algorithm
up to a fraction of its standard error, not up to an absolute amount: an
objective of order 100 is within ``1.5e-6`` of its minimum at the stopping
point, which is a distance of ``sqrt(2 * 1.5e-6)``, about ``2e-3`` standard
errors.  Coefficients: ``1e-6`` plus ``1e-3`` standard errors (observed
``7e-8`` absolute).  Standard errors: ``1e-5`` relative (observed ``7e-8``);
the standard error of a coefficient that the data do not identify (above
``1e3``) is not numerically determined and is required only to exceed ``1e3``
in both implementations.  Maximized log-likelihoods: ``1e-6``
absolute (observed ``8e-8``).  P values: ``1e-4`` relative (observed ``9e-6``,
on a taxon detected in five samples).

A taxon whose detected counts are all equal is excluded at offsets equal to
zero: its likelihood is unbounded there and the value of R is itself
determined by rounding error (see ``conftest.unbounded_likelihood_taxa``).

The indicator that the abundance exposure coefficient is estimable agrees
exactly, and the standard error and the P values of the abundance part are
missing in both implementations when it is not.  The likelihood of such a
taxon is constant along one direction of the parameter space, so its
coefficients are compared in the metric of the Hessian
(``conftest.coefficient_differences``) at the same tolerance, ``1e-3``
(observed ``7e-11``, with ``1.1e-5`` absolute along the flat direction).
"""

import numpy as np
import pytest

from amma._optim import vmmin
from amma.step1 import TaxonLikelihood, fit_taxon, starting_value
from conftest import (
    coefficient_differences,
    flag,
    load,
    make_data,
    scalar,
    standard_error_difference,
    unbounded_likelihood_taxa,
)

STANDARD_ERRORS = ("se_a1", "se_delta1")
LOGLIKS = ("loglik_full", "loglik_no_abund", "loglik_no_prev")
PVALUES = ("p_a1", "p_a1_lrt", "p_a1_wald", "p_delta1_wald", "p_delta1_lrt")


def compare_taxon_fit(ft, ref):
    """Largest differences of one taxon fit from R, by kind."""
    assert ft.ok == bool(ref["ok"][0])
    if not ft.ok:
        assert ft.reason == ref["reason"][0]
        assert ft.n_pos == int(ref["n_pos"][0])
        return {}
    assert ft.conv == bool(ref["conv"][0])
    assert ft.a1_estimable == bool(flag(ref["a1_estimable"])[0])
    if not ft.a1_estimable:
        for name in ("se_a1", "p_a1", "p_a1_lrt", "p_a1_wald"):
            assert np.isnan(getattr(ft, name)), name
    out = {"estimate": 0.0, "estimate_se_units": 0.0, "se": 0.0, "loglik": 0.0, "p": 0.0}
    for name in STANDARD_ERRORS + LOGLIKS + PVALUES:
        a = getattr(ft, name)
        b = float(scalar(ref[name]))
        assert np.isnan(a) == np.isnan(b), name
        if np.isnan(a):
            continue
        if name in PVALUES:
            out["p"] = max(out["p"], abs(a - b) / max(abs(b), 1e-300))
        elif name in LOGLIKS:
            out["loglik"] = max(out["loglik"], abs(a - b))
        else:
            out["se"] = max(out["se"], standard_error_difference([a], [b]))
    out["estimate"], out["estimate_se_units"] = coefficient_differences(ft, ref)
    assert ft.a1_hat == ft.alpha[1] and ft.delta1_hat == ft.delta[1]
    return out


def check(worst):
    assert worst["estimate_se_units"] <= 1e-3
    assert worst["se"] <= 1.0
    assert worst["loglik"] <= 1e-6
    assert worst["p"] <= 1e-4


@pytest.mark.parametrize("offset_name", ["zero", "fixed"])
def test_taxon_fits(offset_name, record_agreement):
    fx = load("taxon")
    data = make_data("main")
    design = data.step1_design()
    offset = np.zeros(data.n) if offset_name == "zero" else load("likelihood")["fixed_offset"]
    unbounded = unbounded_likelihood_taxa(data) & (offset_name == "zero")
    worst = {"estimate": 0.0, "estimate_se_units": 0.0, "se": 0.0, "loglik": 0.0, "p": 0.0}
    n_compared = 0
    for rec in fx["fits"]:
        if rec["offset"][0] != offset_name:
            continue
        j = int(scalar(rec["j"])) - 1
        ft = fit_taxon(data.counts[:, j], design, offset)
        if unbounded[j]:
            # Both implementations report a fitted taxon; the maximized value
            # itself is not reproducible.
            assert ft.ok and bool(rec["fit"]["ok"][0])
            continue
        diff = compare_taxon_fit(ft, rec["fit"])
        if diff:
            n_compared += 1
        for key, value in diff.items():
            worst[key] = max(worst[key], value)
    assert n_compared >= 30
    for key, value in worst.items():
        record_agreement(f"b.taxon_{key}", value)
    check(worst)


def test_taxa_detected_in_one_exposure_group(record_agreement):
    """The abundance exposure coefficient is not estimable; the presence part is fitted."""
    fx = load("taxon")
    data = make_data("one_group")
    design = data.step1_design()
    offset = load("likelihood")["fixed_offset"]
    worst = {"estimate": 0.0, "estimate_se_units": 0.0, "se": 0.0, "loglik": 0.0, "p": 0.0}
    assert len(fx["one_group"]) == 2
    for rec in fx["one_group"]:
        j = int(scalar(rec["j"])) - 1
        ft = fit_taxon(data.counts[:, j], design, offset)
        assert ft.ok and not ft.a1_estimable
        assert np.isfinite(ft.a1_hat) and np.isfinite(ft.loglik_no_abund)
        assert np.isfinite(ft.delta1_hat) and np.isfinite(ft.sigma)
        for key, value in compare_taxon_fit(ft, rec["fit"]).items():
            worst[key] = max(worst[key], value)
    for key, value in worst.items():
        record_agreement(f"b.one_group_{key}", value)
    check(worst)


def test_latent_presence_test(record_agreement):
    fx = load("taxon")
    data = make_data("main")
    design = data.step1_design()
    offset = load("likelihood")["fixed_offset"]
    worst = {"estimate": 0.0, "estimate_se_units": 0.0, "se": 0.0, "loglik": 0.0, "p": 0.0}
    for rec in fx["latent"][:6]:
        j = int(scalar(rec["j"])) - 1
        ft = fit_taxon(data.counts[:, j], design, offset, latent_presence_test=True)
        for key, value in compare_taxon_fit(ft, rec["fit"]).items():
            worst[key] = max(worst[key], value)
    for key, value in worst.items():
        record_agreement(f"b.latent_{key}", value)
    check(worst)


def test_optimizer_path_and_starting_value(record_agreement):
    """Same starting value and same number of iterations as ``optim`` from every start."""
    fx = load("taxon")
    data = make_data("main")
    design = data.step1_design()
    offset = load("likelihood")["fixed_offset"]
    runs = 0
    fn_count_differs = 0
    worst_start = 0.0
    worst_value = 0.0
    for rec in fx["fits"]:
        if rec["offset"][0] != "fixed" or not bool(rec["fit"]["ok"][0]):
            continue
        j = int(scalar(rec["j"])) - 1
        if j % 3:
            continue
        lik = TaxonLikelihood(data.counts[:, j], design, offset)
        worst_start = max(worst_start, float(np.max(np.abs(starting_value(lik) - rec["theta0"]))))
        for st in rec["starts"]:
            res = vmmin(st["start"], lik.nll, lik.gradient, maxit=300)
            fn_ref, gr_ref = (int(v) for v in st["counts"])
            assert res.gr_count == gr_ref
            assert res.convergence == int(scalar(st["convergence"]))
            fn_count_differs += res.fn_count != fn_ref
            ref_value = float(scalar(st["value"]))
            worst_value = max(worst_value, abs(res.value - ref_value) / max(1.0, abs(ref_value)))
            runs += 1
    assert runs >= 100
    record_agreement("b.starting_value", worst_start)
    record_agreement("b.optimum_value_relative", worst_value)
    record_agreement("b.share_of_runs_with_other_function_count", fn_count_differs / runs)
    assert worst_start <= 1e-10
    assert worst_value <= 1e-8
