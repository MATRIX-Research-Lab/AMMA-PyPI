"""Stage (h): the direct effect of the fit and the effect estimates.

The effect estimates are compared with the values computed with the R
package AMMA from the Step-1 quantities of R, with the fold assignment and
the Monte Carlo draws of R.  The draws of the effect functionals are standard
normal numbers of R (inversion of ``unif_rand``, with the quantile function of
R, ``amma._rmath.qnorm``) and uniform numbers of R (:mod:`amma.rcompat`), so
the estimates agree to rounding error and not only to Monte Carlo error.

Tolerances: estimates and influence values ``1e-9`` absolute; standard
errors ``1e-8`` relative.  The standard errors of the binary outcome carry
the Jacobian of the integrated refit of the direct effect, computed by
central differences with step ``1e-6``, which amplifies rounding error by
about ``1e6`` (observed ``5e-10`` relative); the Hessians of the Step-1 fits
are central differences with step ``1e-3``.  The effect labels, the taxa,
the reported indicators and the exposure models are identical.

The de-sparsified exposure coefficient, which replaces the refit when the
refit fails, is compared for the four outcome types at ``1e-9``.
The integrated binary direct-refit influence uses ``3e-9`` absolute across
fixtures, including its copy in the theta_Z parameter column. Its numerical
Jacobian amplifies floating-point differences between BLAS kernels.
"""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

import amma
from amma import rcompat
from amma.direct import desparsified_direct
from amma.effects import _effects
from amma.procedure import _fit
from conftest import load, make_data, max_abs_diff, max_rel_diff, scalar, step1_from_fixture

RESPONSES = ("gaussian", "binary", "ordinal", "count")


def _seed():
    return int(scalar(load("step2")["seed"]))


@cache
def fit_from_reference(which, response):
    data = make_data(which, response)
    kwargs = {}
    step1 = step1_from_fixture(load("step1")["main" if which == "main" else "one_group_supplied"])
    if which == "one_group":
        kwargs["offsets"] = load("step1")["one_group"]["sample_offset"]
    seed = _seed()
    return _fit(
        data.counts,
        data.exposure,
        data.response,
        response,
        data.covariates,
        seed=seed,
        step1=step1,
        foldid=rcompat.r_foldid(data.n, 10, seed),
        integration_uniforms=rcompat.r_integration_uniforms(1),
        taxon_names=data.taxon_names,
        **kwargs,
    )


def direct_influence_tolerance(engine):
    return 3e-9 if engine == "integrated_binomial" else 1e-9


def compare_effects(eff, ref, *, direct_engine, tol=1e-9, se_tol=1e-8):
    tab = ref["effects"]
    assert list(eff.effects["effect"]) == list(tab["effect"])
    assert np.array_equal(eff.effects["j"], np.asarray(tab["j"], dtype=float), equal_nan=True)
    assert np.array_equal(eff.effects["cut"], np.asarray(tab["cut"], dtype=int))
    for name in ("reported", "in_family"):
        expected = [None if v is None or v == "NA" else bool(v) for v in tab[name]]
        assert [None if v is None else bool(v) for v in eff.effects[name]] == expected, name
    assert list(eff.effects["exposure_model"]) == list(tab["exposure_model"])
    assert np.array_equal(eff.effects["n_reported"], np.asarray(tab["n_reported"], dtype=int))
    assert eff.method == scalar(ref["method"])
    worst = {
        "estimate": max(max_abs_diff(eff.effects[c], tab[c]) for c in ("estimate",)),
        "se": max_rel_diff(eff.effects["se"], tab["se"], floor=1e-12),
        "interval": max(max_abs_diff(eff.effects[c], tab[c]) for c in ("lower", "upper")),
        "influence": max_abs_diff(eff.influence, ref["influence"]),
        "se_parts": max(
            max_rel_diff(eff.components["se_outcome"], ref["se_outcome"], floor=1e-12),
            max_rel_diff(eff.components["se_step1"], ref["se_step1"], floor=1e-12),
        ),
    }
    par = ref["parameters"]
    worst["parameters"] = max(
        max_abs_diff(eff.parameters[c], par[c])
        for c in ("beta_raw", "beta_std", "background_raw", "anchor_raw", "nuisance")
    )
    worst["parameters"] = max(
        worst["parameters"], abs(eff.parameters["theta_Z"] - float(scalar(par["theta_Z"])))
    )
    assert list(eff.parameters["beta_source"]) == list(par["beta_source"])
    assert eff.parameters["theta_source"] == scalar(par["theta_source"])
    assert np.array_equal(
        eff.parameters["degenerate"], np.atleast_1d(par["degenerate"]).astype(int)
    )
    assert np.array_equal(
        eff.parameters["column"]["degenerate"], np.asarray(par["column"]["degenerate"], bool)
    )
    assert worst["estimate"] <= tol
    assert worst["interval"] <= max(tol, 1e-8)
    assert worst["influence"] <= tol
    assert worst["parameters"] <= tol
    assert worst["se"] <= se_tol
    assert worst["se_parts"] <= se_tol
    if "parameter_influence" in ref and ref["parameter_influence"] is not None:
        assert list(eff.components["parameter_names"]) == list(ref["parameter_names"])
        parameter_diffs = []
        for j, name in enumerate(eff.components["parameter_names"]):
            diff = max_abs_diff(
                eff.components["parameter_influence"][:, j], ref["parameter_influence"][:, j]
            )
            limit = direct_influence_tolerance(direct_engine) if name == "theta_Z" else tol
            assert diff <= limit, name
            parameter_diffs.append(diff)
        worst["parameter_influence"] = max(parameter_diffs)
        worst["gradient"] = max_abs_diff(eff.components["gradient"], ref["gradient"])
        assert worst["gradient"] <= tol
    return worst


@pytest.mark.parametrize("response", RESPONSES)
def test_effects_from_reference_step1(response, record_agreement):
    res = fit_from_reference("main", response)
    worst = compare_effects(
        amma.effects(res), load("effects")[response], direct_engine=res.direct.engine
    )
    for key, value in worst.items():
        record_agreement(f"h.{response}.{key}", value)


def test_selected_overall_effect_sums_whole_taxa_once():
    res = fit_from_reference("main", "gaussian")
    reported = res.reported_pairs()
    effects = amma.effects(res).effects
    taxa = np.unique(reported["index"])
    full = (effects["effect"] == "NIE") & np.isin(effects["j"], taxa)
    reported_parts = {
        (j, "NIE_a" if part == "abundance" else "NIE_p")
        for j, part in zip(reported["index"], reported["part"])
    }
    selected_part_sum = sum(
        est
        for j, effect, est in zip(effects["j"], effects["effect"], effects["estimate"])
        if (j, effect) in reported_parts
    )
    whole_taxon_sum = np.sum(effects["estimate"][full])
    assert taxa.size > 0
    assert abs(whole_taxon_sum - selected_part_sum) > 0.1
    np.testing.assert_allclose(
        effects["estimate"][effects["effect"] == "OIE_selected"], [whole_taxon_sum]
    )

    # Reporting the second tested part of an already reported taxon should
    # neither add the taxon to the sum again nor change its whole-taxon NIE.
    j = res.table["j"]
    dual_flags = res.table["reported"] | (j == 14)
    assert np.count_nonzero(dual_flags) == reported.nrow + 1
    both_parts = replace(res, table=res.table.with_columns(reported=dual_flags))
    revised = amma.effects(both_parts).effects
    np.testing.assert_allclose(
        revised["estimate"][revised["effect"] == "OIE_selected"], [whole_taxon_sum]
    )


def test_effects_settings():
    """Another contrast, two chunks of draws, another seed and another level."""
    res = fit_from_reference("main", "binary")
    eff = amma.effects(res, contrast=(2, -1), draws=250, seed=7, level=0.9)
    ref = load("effects")["binary_variant"]
    assert eff.draws == int(scalar(ref["draws"])) == 250
    compare_effects(eff, ref, direct_engine=res.direct.engine)


@pytest.mark.parametrize("response", RESPONSES)
def test_effects_one_group(response, record_agreement):
    """Taxa detected in one exposure group only, with the hurdle exposure model."""
    res = fit_from_reference("one_group", response)
    ref = load("effects")["one_group"][response]
    eff = _effects(res, (1.0, 0.0), 0.95, 200, 1)
    assert "hurdle" in set(eff.effects["exposure_model"])
    worst = compare_effects(eff, ref, direct_engine=res.direct.engine)
    record_agreement(f"h.one_group_{response}.estimate", worst["estimate"])
    record_agreement(f"h.one_group_{response}.se", worst["se"])


@pytest.mark.parametrize("which", ["main", "one_group"])
@pytest.mark.parametrize("response", RESPONSES)
def test_direct_effect(which, response, record_agreement):
    res = fit_from_reference(which, response)
    ref = load("effects")[response if which == "main" else "one_group"]
    ref = ref["direct"] if which == "main" else ref[response]["direct"]
    assert res.direct.engine == scalar(ref["engine"])
    assert np.array_equal(res.direct.active, np.atleast_1d(ref["active"]).astype(int))
    influence_diff = max_abs_diff(res.direct.influence, ref["influence"])
    coefficient_diff = max_abs_diff(res.direct.coefficients, ref["coefficients"])
    assert influence_diff <= direct_influence_tolerance(res.direct.engine)
    assert coefficient_diff <= 1e-9
    ds = desparsified_direct(res.step2)
    table = ref["desparsified"]
    assert ds.engine == scalar(ref["desparsified_engine"])
    for name in ("variance_method", "nodewise", "method"):
        assert ds.table[name] == scalar(table[name]), name
    worst_ds = max(
        max_abs_diff(ds.table["estimate"], table["estimate"]),
        max_rel_diff(ds.table["se"], table["se"], floor=1e-12),
        max_abs_diff(ds.score_effect, ref["desparsified_score"]),
        max_rel_diff(ds.denominator, ref["desparsified_denominator"]),
    )
    assert worst_ds <= 1e-9
    record_agreement(
        f"h.direct_{which}_{response}", max(influence_diff, coefficient_diff, worst_ds)
    )


def test_effects_refused_with_adjustment_set():
    data = make_data("main", "gaussian")
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "gaussian",
        data.covariates,
        seed=_seed(),
        step1=step1_from_fixture(load("step1")["main"]),
        adjustment="pds",
    )
    with pytest.raises(ValueError, match="adjustment set"):
        amma.effects(res)


def test_complete_procedure_effects(step1_main, record_agreement):
    """Step 1 computed in Python: the tolerances of the complete procedure."""
    data = make_data("main", "binary")
    seed = _seed()
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "binary",
        data.covariates,
        seed=seed,
        step1=step1_main,
    )
    ref = load("effects")["binary"]
    eff = amma.effects(res)
    estimate = max_abs_diff(eff.effects["estimate"], ref["effects"]["estimate"])
    se = max_rel_diff(eff.effects["se"], ref["effects"]["se"], floor=1e-12)
    record_agreement("complete.effects_binary.estimate", estimate)
    record_agreement("complete.effects_binary.se", se)
    assert estimate <= 1e-5
    assert se <= 1e-4
