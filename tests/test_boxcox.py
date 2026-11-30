"""The Box-Cox scale of the abundance part (``boxcox_lambda = 0.5``).

The values are compared with values computed with the R package AMMA at the
same parameter, at the tolerances of the stages of the log scale:

- transformed values, detection limits and Jacobian: ``1e-12`` relative;
- taxon likelihood at fixed parameters: objective, gradient and score
  ``1e-12`` relative, Hessian (central differences of the gradient)
  ``1e-8`` relative;
- taxon fits at fixed offsets: starting value ``1e-10``, coefficients ``1e-6``
  absolute plus ``1e-3`` standard errors, P values ``1e-4`` relative;
- complete Step 1 (offsets on the log scale, final fit on the transformed
  scale): offsets ``1e-6``, coefficients as above;
- reconstruction, Steps 2 and 3, adjustment set and effect estimates from the
  Step-1 quantities of R: ``1e-9`` absolute and relative (standard errors of
  effects ``1e-8`` relative); with Step 1 computed in Python, ``1e-5``
  absolute and ``1e-4`` relative.

Tested families, retained pairs and reported pairs are identical.
"""

from functools import cache

import numpy as np
import pytest

import amma
from amma import rcompat
from amma.procedure import _fit
from amma.step1 import (
    TransformedTaxonLikelihood,
    boxcox_scale,
    check_boxcox_lambda,
    fit_step1,
    fit_taxon,
    starting_value,
)
from amma.step2 import build_bundle
from conftest import (
    coefficient_differences,
    load,
    make_data,
    max_abs_diff,
    max_rel_diff,
    scalar,
    step1_from_fixture,
)
from test_stage_fg_step2_step3 import compare_fit
from test_stage_h_effects import compare_effects
from test_stage_i_adjustment import compare_adjustment

LAMBDA = 0.5
RESPONSES = ("gaussian", "binary", "ordinal", "count")


def fx():
    return load("boxcox")


@cache
def reference_step1(which):
    s1 = step1_from_fixture(fx()["step1"][which])
    s1.boxcox_lambda = LAMBDA
    return s1


def _seed():
    return int(scalar(fx()["seed"]))


def _main_fit(response, step1, **kwargs):
    data = make_data("main", response)
    return _fit(
        data.counts,
        data.exposure,
        data.response,
        response,
        data.covariates,
        seed=_seed(),
        step1=step1,
        boxcox_lambda=LAMBDA,
        taxon_names=data.taxon_names,
        **kwargs,
    )


@cache
def fit_from_reference(response):
    return _main_fit(response, reference_step1("main"))


def test_scale(record_agreement):
    ref = fx()["scale"]
    data = make_data("main")
    sc = boxcox_scale(data.counts, ref["offset"], LAMBDA)
    worst = max(
        max_rel_diff(sc.w, ref["W"], floor=1e-300),
        max_rel_diff(sc.zeta, ref["zeta"], floor=1e-300),
        max_rel_diff(sc.log_jacobian, ref["log_jacobian"], floor=1e-300),
    )
    record_agreement("boxcox.scale", worst)
    assert worst <= 1e-12


def test_likelihood(record_agreement):
    ref = fx()
    data = make_data("main")
    off = ref["scale"]["offset"]
    sc = boxcox_scale(data.counts, off, LAMBDA)
    design = data.step1_design()
    worst = {"value": 0.0, "hessian": 0.0}
    for case in ref["likelihood"]:
        j = int(scalar(case["j"])) - 1
        lik = TransformedTaxonLikelihood(data.counts[:, j], design, off, sc.taxon(j))
        theta = np.asarray(case["theta"], dtype=float)
        worst["value"] = max(
            worst["value"],
            max_rel_diff(lik.nll(theta), case["nll"], floor=1.0),
            max_rel_diff(lik.gradient(theta), case["gradient"], floor=1.0),
            max_rel_diff(lik.score(theta), case["score"], floor=1.0),
        )
        # The Hessian is a central difference of the gradient with step 1e-3,
        # so its rounding error is that of the gradient, whose terms are of the
        # order of the largest entry; the difference is measured relative to
        # the largest entry of the matrix.
        hess_ref = np.asarray(case["hessian"], dtype=float)
        scale = max(float(np.max(np.abs(hess_ref))), 1.0)
        worst["hessian"] = max(
            worst["hessian"], float(np.max(np.abs(lik.hessian(theta) - hess_ref))) / scale
        )
    for key, value in worst.items():
        record_agreement(f"boxcox.likelihood.{key}", value)
    assert worst["value"] <= 1e-12
    assert worst["hessian"] <= 1e-8


def test_taxon_fits(record_agreement):
    ref = fx()
    data = make_data("main")
    off = ref["scale"]["offset"]
    sc = boxcox_scale(data.counts, off, LAMBDA)
    design = data.step1_design()
    worst = {"start": 0.0, "units": 0.0, "p": 0.0}
    for rec in ref["taxon"]:
        j = int(scalar(rec["j"])) - 1
        r = rec["fit"]
        fit = fit_taxon(data.counts[:, j], design, off, transformed=sc.taxon(j))
        assert fit.ok == bool(scalar(r["ok"]))
        if not fit.ok:
            continue
        lik = TransformedTaxonLikelihood(data.counts[:, j], design, off, sc.taxon(j))
        worst["start"] = max(worst["start"], max_abs_diff(starting_value(lik), rec["theta0"]))
        _, units = coefficient_differences(fit, r)
        worst["units"] = max(worst["units"], units)
        for name in ("p_a1", "p_delta1_wald"):
            worst["p"] = max(worst["p"], max_rel_diff(getattr(fit, name), r[name], floor=1e-300))
        assert fit.a1_estimable == bool(scalar(r["a1_estimable"]))
    for key, value in worst.items():
        record_agreement(f"boxcox.taxon.{key}", value)
    assert worst["start"] <= 1e-10
    assert worst["units"] <= 1e-3
    assert worst["p"] <= 1e-4


@cache
def python_step1_main():
    return fit_step1(make_data("main"), boxcox_lambda=LAMBDA)


def _compare_step1(py, ref, label, record_agreement):
    offsets = max_abs_diff(py.offsets, ref["sample_offset"])
    units = 0.0
    p = 0.0
    fits = ref["fits"]
    if isinstance(fits, dict):
        fits = list(fits.values())
    for fit, r in zip(py.fits, fits):
        assert fit.ok == bool(scalar(r["ok"]))
        if not fit.ok:
            continue
        units = max(units, coefficient_differences(fit, r)[1])
        p = max(p, max_rel_diff(fit.p_a1, r["p_a1"], floor=1e-300))
    record_agreement(f"boxcox.step1_{label}.offsets", offsets)
    record_agreement(f"boxcox.step1_{label}.coefficients_se_units", units)
    record_agreement(f"boxcox.step1_{label}.p", p)
    assert offsets <= 1e-6
    assert units <= 1e-3
    assert p <= 1e-4
    assert py.boxcox_lambda == LAMBDA


def test_step1_estimated_offsets(record_agreement):
    _compare_step1(python_step1_main(), fx()["step1"]["main"], "main", record_agreement)


def test_step1_supplied_offsets_latent(record_agreement):
    data = make_data("small")
    py = fit_step1(
        data,
        offsets=fx()["step1"]["latent_values"],
        latent_presence_test=True,
        boxcox_lambda=LAMBDA,
    )
    _compare_step1(py, fx()["step1"]["latent"], "latent", record_agreement)


def test_reconstruction(record_agreement):
    ref = fx()["bundle"]
    res = fit_from_reference("gaussian")
    data = make_data("main")
    bundle = build_bundle(data, reference_step1("main"), res.screening.taxa, res.screening.parts)
    worst = max(max_abs_diff(bundle.m, ref["M"]), max_abs_diff(bundle.omega, ref["omega"]))
    post = ref["posterior"]
    for name in ("rho", "mu_latent", "kappa"):
        worst = max(worst, max_abs_diff(getattr(bundle.posterior, name), post[name]))
    record_agreement("boxcox.reconstruction", worst)
    assert worst <= 1e-9


@pytest.mark.parametrize("response", RESPONSES)
def test_procedure_from_reference_step1(response, record_agreement):
    res = fit_from_reference(response)
    worst = compare_fit(res, fx()["fits"][response], tol=1e-9, p_tol=1e-9)
    for key, value in worst.items():
        record_agreement(f"boxcox.{response}.{key}", value)
    assert res.boxcox_lambda == LAMBDA
    assert "Box-Cox scale, lambda = 0.5" in repr(res)


@pytest.mark.parametrize("response", RESPONSES)
def test_effects(response, record_agreement):
    res = fit_from_reference(response)
    worst = compare_effects(
        amma.effects(res), fx()["effects"][response], direct_engine=res.direct.engine
    )
    for key, value in worst.items():
        record_agreement(f"boxcox.effects_{response}.{key}", value)


def test_adjustment_set(record_agreement):
    data = make_data("main", "gaussian")
    res = _main_fit(
        "gaussian",
        reference_step1("main"),
        adjustment="pds",
        foldid=rcompat.r_foldid(data.n, 10, _seed()),
    )
    ref = fx()["pds"]
    worst = compare_fit(res, ref, tol=1e-9, p_tol=1e-9)
    compare_adjustment(res, ref)
    record_agreement("boxcox.pds.estimates", worst["estimates"])


def test_supplied_offsets_latent_and_convergence(record_agreement):
    seed = int(scalar(fx()["small_seed"]))
    data = make_data("small", "count")
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "count",
        data.covariates,
        seed=seed,
        step1=reference_step1("latent"),
        offsets=fx()["step1"]["latent_values"],
        prevalence_statistic="latent",
        boxcox_lambda=LAMBDA,
    )
    compare_fit(res, fx()["small_count_latent"], tol=1e-9, p_tol=1e-9)
    data = make_data("small", "gaussian")
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "gaussian",
        data.covariates,
        seed=seed,
        step1=reference_step1("conv"),
        boxcox_lambda=LAMBDA,
    )
    compare_fit(res, fx()["small_gaussian_conv"], tol=1e-9, p_tol=1e-9)


def test_one_group_hurdle_effects():
    data = make_data("one_group", "gaussian")
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "gaussian",
        data.covariates,
        seed=_seed(),
        step1=reference_step1("one_group"),
        offsets=fx()["step1"]["one_group_values"],
        boxcox_lambda=LAMBDA,
    )
    compare_fit(res, fx()["one_group_gaussian"], tol=1e-9, p_tol=1e-9)
    ref = fx()["one_group_effects"]
    if "error" in ref:
        with pytest.raises(RuntimeError):
            amma.effects(res)
    else:
        compare_effects(amma.effects(res), ref, direct_engine=res.direct.engine)


def test_complete_procedure(record_agreement):
    """Step 1 computed in Python, through the public entry point."""
    data = make_data("main", "binary")
    res = amma.fit(
        data.counts,
        data.exposure,
        data.response,
        "binary",
        data.covariates,
        seed=_seed(),
        boxcox_lambda=LAMBDA,
        taxon_names=data.taxon_names,
    )
    worst = compare_fit(res, fx()["fits"]["binary"], tol=1e-5, p_tol=1e-4)
    record_agreement("boxcox.complete_binary.estimates", worst["estimates"])
    record_agreement("boxcox.complete_binary.p", worst["p"])
    eff = amma.effects(res)
    ref = fx()["effects"]["binary"]["effects"]
    estimate = max_abs_diff(eff.effects["estimate"], ref["estimate"])
    se = max_rel_diff(eff.effects["se"], ref["se"], floor=1e-12)
    record_agreement("boxcox.complete_effects_binary.estimate", estimate)
    record_agreement("boxcox.complete_effects_binary.se", se)
    assert estimate <= 1e-5 and se <= 1e-4


def test_invalid_values_are_refused():
    data = make_data("small")
    common = (data.counts, data.exposure, data.response, "continuous", data.covariates)
    for bad in (-0.1, float("nan"), float("inf"), "0.5", [0.5], True, None):
        with pytest.raises(ValueError, match="boxcox_lambda"):
            amma.fit(*common, seed=1, boxcox_lambda=bad)
        with pytest.raises(ValueError, match="boxcox_lambda"):
            check_boxcox_lambda(bad)
    assert check_boxcox_lambda(0) == 0.0 and check_boxcox_lambda(np.float64(1.5)) == 1.5
    step1 = step1_from_fixture(load("step1")["conv"])
    with pytest.raises(ValueError, match="boxcox_lambda"):
        _fit(*common, seed=1, step1=step1, boxcox_lambda=0.5)


def test_continuity_at_small_lambda():
    """At a very small lambda the transformed model approaches the log scale.

    With ``lambda = 1e-8`` the transformed values differ from the log-scale
    values by about ``lambda u^2 / 2``, and the taxon fits agree with those of
    the log scale to that order; R gives the same fits.
    """
    ref = fx()
    data = make_data("main")
    off = ref["scale"]["offset"]
    small = float(scalar(ref["small_lambda"]))
    sc = boxcox_scale(data.counts, off, small)
    det = data.counts > 0
    log_scale = np.log(np.where(det, data.counts, 1.0)) - off[:, None]
    assert max_abs_diff(sc.w[det], log_scale[det]) <= 1e-6
    assert max_abs_diff(sc.zeta, -off) <= 1e-6
    design = data.step1_design()
    taxa = [int(scalar(c["j"])) for c in ref["likelihood"][::4]]
    fits = ref["small_lambda_taxon"]
    if isinstance(fits, dict):
        fits = list(fits.values())
    for j, r in zip(taxa, fits):
        transformed = fit_taxon(data.counts[:, j - 1], design, off, transformed=sc.taxon(j - 1))
        default = fit_taxon(data.counts[:, j - 1], design, off)
        log_scale = {"delta": default.delta, "alpha": default.alpha, "sigma": [default.sigma]}
        _, units = coefficient_differences(transformed, log_scale)
        assert units <= 1e-2
        assert abs(transformed.p_a1 - default.p_a1) <= 1e-3 * default.p_a1
        _, units = coefficient_differences(transformed, r)
        assert units <= 1e-3


def test_default_is_the_log_scale():
    """``boxcox_lambda = 0`` is the default procedure."""
    data = make_data("small")
    step1 = step1_from_fixture(load("step1")["conv"])
    common = (data.counts, data.exposure, data.response, "gaussian", data.covariates)
    a = _fit(*common, seed=1, step1=step1)
    b = _fit(*common, seed=1, step1=step1, boxcox_lambda=0)
    for name in ("p", "estimate", "se", "exposure_p"):
        assert np.array_equal(a.table[name], b.table[name], equal_nan=True)
    assert a.boxcox_lambda == 0.0 and "Box-Cox" not in repr(a)
