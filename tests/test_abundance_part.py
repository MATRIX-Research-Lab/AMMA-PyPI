"""The test of the abundance exposure coefficient: F reference and estimability.

*F reference.*  The P value of the likelihood-ratio statistic ``L`` of a taxon
detected in ``m`` samples, with ``q`` columns of the design, is
``P(F(1, m - q) >= (m - q) (exp(L / m) - 1))``.  The upper tail of the F
distribution is compared with ``pf(x, 1, df2, lower.tail = FALSE)`` of R on a
grid of ``x`` from ``1e-300`` to ``1e300`` and of ``df2`` from 1 to ``1e6``,
and the P value is compared with ``amma_step1_abundance_p()`` of R
on a grid of ``L``, ``m`` and ``q``.  Tolerance: ``1e-12`` relative for every
P value of at least ``1e-300`` (observed ``1.7e-13``).  The procedure bounds a
P value below by ``1e-300`` before it converts the value to a normal score, so
smaller values are required only to be below that bound in both
implementations; the normal scores agree to ``1e-12`` (observed ``7e-15``).

*Estimability.*  The rank of the design of the detected samples is compared
with ``qr(X)$rank`` of R (LINPACK ``dqrdc2``, tolerance ``1e-7``, limited
column pivoting), together with the pivot order and the decision of
``amma_step1_abundance_estimable()``, on designs that include a column that is
constant on the detected samples, collinear columns, columns that are
collinear up to noise on both sides of the tolerance, and at most as many
detected samples as columns.  Ranks, pivot orders and decisions agree exactly.
"""

import numpy as np
import pytest

from amma._linalg import qr_decompose
from amma._rmath import pchisq1_upper, pf1_upper, signed_z_from_two_sided_p
from amma.step1 import abundance_estimable, abundance_lrt_p, fit_taxon
from conftest import flag, load, make_data, max_abs_diff, one_group_taxa, scalar

P_FLOOR = 1e-300


def tail_differences(got, ref):
    """Largest relative difference of the P values of at least ``1e-300``."""
    got = np.asarray(got, dtype=float)
    ref = np.asarray(ref, dtype=float)
    assert np.array_equal(np.isnan(got), np.isnan(ref)), "missing values do not match"
    keep = ~np.isnan(ref)
    got, ref = got[keep], ref[keep]
    assert np.all((got >= 0) & (got <= 1))
    large = ref >= P_FLOOR
    assert np.all(got[~large] <= P_FLOOR * (1 + 1e-9))
    return float(np.max(np.abs(got[large] - ref[large]) / ref[large])), int(np.sum(large))


def test_f_upper_tail(record_agreement):
    fx = load("rmath")["pf"]
    got = pf1_upper(fx["x"], fx["df2"])
    worst, n = tail_differences(got, fx["p"])
    record_agreement("rmath.f_upper_tail", worst)
    assert n >= 1000
    assert worst <= 1e-12
    assert np.min(fx["p"][fx["p"] > 0]) < 1e-300 and np.max(fx["p"]) == 1.0
    # A zero statistic has P value one and an infinite statistic P value zero.
    assert np.all(got[fx["x"] == 0] == 1.0)
    assert np.all(got[np.isinf(fx["x"])] == 0.0)
    assert np.isnan(pf1_upper(np.nan, 5.0))
    z_py = signed_z_from_two_sided_p(got, 1.0)
    z_ref = signed_z_from_two_sided_p(fx["p"], 1.0)
    d_z = max_abs_diff(z_py, z_ref)
    record_agreement("rmath.f_upper_tail_normal_score", d_z)
    assert d_z <= 1e-12


def test_abundance_p_value(record_agreement):
    fx = load("rmath")["abundance_p"]
    got = np.array(
        [
            abundance_lrt_p(float(stat), int(m), int(q))
            for stat, m, q in zip(fx["statistic"], fx["m"], fx["q"], strict=True)
        ]
    )
    # No residual degree of freedom: the P value is missing.
    without_df = fx["m"] - fx["q"] < 1
    assert np.any(without_df) and np.all(np.isnan(got[without_df]))
    assert np.all(np.isfinite(got[~without_df]))
    worst, n = tail_differences(got, fx["p"])
    record_agreement("rmath.abundance_p", worst)
    assert n >= 1000
    assert worst <= 1e-12
    d_z = max_abs_diff(signed_z_from_two_sided_p(got, 1.0), signed_z_from_two_sided_p(fx["p"], 1.0))
    record_agreement("rmath.abundance_p_normal_score", d_z)
    assert d_z <= 1e-12
    assert np.isnan(abundance_lrt_p(float("nan"), 20, 4))
    assert abundance_lrt_p(0.0, 20, 4) == 1.0
    assert abundance_lrt_p(1e6, 6, 4) == 0.0


def test_f_reference_against_chi_squared_reference():
    """The F reference gives the larger P value, and the two agree for many detections."""
    statistic = np.array([0.5, 1.0, 3.84, 6.63, 10.0, 25.0])
    chi_squared = pchisq1_upper(statistic)
    for m, q in ((5, 4), (8, 4), (20, 4), (60, 3), (500, 4)):
        f_reference = np.array([abundance_lrt_p(float(s), m, q) for s in statistic])
        assert np.all(f_reference > chi_squared)
    few = np.array([abundance_lrt_p(float(s), 6, 4) for s in statistic])
    many = np.array([abundance_lrt_p(float(s), 60, 4) for s in statistic])
    assert np.all(few > many)
    large = np.array([abundance_lrt_p(float(s), 10**7, 4) for s in statistic])
    assert np.max(np.abs(large - chi_squared) / chi_squared) <= 1e-4
    # Closed forms: P(F(1, 1) >= x) = 1 - (2 / pi) atan(sqrt(x)) and
    # P(F(1, 2) >= x) = 1 - sqrt(x / (2 + x)), at the statistic L with
    # (m - q) (exp(L / m) - 1) = x.
    for x in (0.25, 1.0, 2.0, 30.0):
        one = abundance_lrt_p(5 * np.log1p(x / 1), 5, 4)
        two = abundance_lrt_p(6 * np.log1p(x / 2), 6, 4)
        assert one == pytest.approx(1 - 2 / np.pi * np.arctan(np.sqrt(x)), rel=1e-12)
        assert two == pytest.approx(1 - np.sqrt(x / (2 + x)), rel=1e-12)


@pytest.mark.parametrize("key", ["main", "one_group", "one", "conv", "supplied", "latent"])
def test_reference_table_uses_the_f_reference(key, record_agreement):
    """The P values of the Step-1 tables of R are those of the F reference."""
    tab = load("step1")[key]["table"]
    q = make_data("main").step1_design().shape[1]
    estimable = flag(tab["a1_estimable"])
    ok = np.asarray(tab["ok"], dtype=bool)
    assert np.any(estimable) and not np.any(estimable & ~ok)
    for name in ("se_a1", "p_a1", "p_a1_lrt", "p_a1_wald"):
        assert np.all(np.isnan(tab[name][ok & ~estimable])), name
    statistic = 2.0 * (tab["loglik_full"] - tab["loglik_no_abund"])
    rows = np.flatnonzero(estimable & np.isfinite(statistic))
    assert rows.size >= 10
    expected = np.array(
        [abundance_lrt_p(max(0.0, float(statistic[i])), int(tab["n_pos"][i]), q) for i in rows]
    )
    worst, _ = tail_differences(expected, tab["p_a1_lrt"][rows])
    record_agreement("rmath.reference_table_p", worst)
    assert worst <= 1e-12
    chi_squared = pchisq1_upper(np.maximum(statistic[rows], 0.0))
    assert np.all(tab["p_a1_lrt"][rows] >= chi_squared - 1e-15)


def test_rank_and_estimability_against_r():
    cases = load("rmath")["rank"]
    assert len(cases) >= 60
    decisions = []
    for case in cases:
        label = str(scalar(case["label"]))
        design = np.asarray(case["D"], dtype=float)
        detected = np.asarray(case["detected"]).astype(bool)
        qr = qr_decompose(design[detected])
        assert qr.rank == int(scalar(case["rank"])), label
        assert np.array_equal(qr.pivot + 1, np.asarray(case["pivot"]).astype(int)), label
        expected = bool(flag(case["estimable"])[0])
        assert abundance_estimable(design, detected) == expected, label
        decisions.append(expected)
    assert any(decisions) and not all(decisions)


def test_estimability_rule():
    rng = np.random.default_rng(7)
    n = 40
    exposure = np.repeat([0.0, 1.0], n // 2)
    covariates = rng.normal(size=(n, 2))
    design = np.column_stack([np.ones(n), exposure, covariates])
    both = np.zeros(n, dtype=bool)
    both[[1, 3, 5, 8, 22, 25, 30, 33]] = True
    assert abundance_estimable(design, both)
    # Detected in one exposure group only: the exposure is constant on the detected samples.
    assert not abundance_estimable(design, both & (exposure == 1))
    assert not abundance_estimable(design, both & (exposure == 0))
    assert not abundance_estimable(design, exposure == 1)
    # A continuous exposure that takes one value on the detected samples.
    dose = np.where(both, 2.5, rng.normal(size=n))
    assert not abundance_estimable(np.column_stack([np.ones(n), dose, covariates]), both)
    # A covariate that is constant on the detected samples.
    constant = np.column_stack([np.ones(n), exposure, np.where(both, 1.0, 0.0), covariates[:, 0]])
    assert not abundance_estimable(constant, both)
    # At most as many detected samples as columns: no residual degree of freedom.
    four = np.zeros(n, dtype=bool)
    four[[1, 3, 22, 25]] = True
    five = four.copy()
    five[30] = True
    assert qr_decompose(design[four]).rank == 4
    assert not abundance_estimable(design, four)
    assert abundance_estimable(design, five)
    assert not abundance_estimable(design, np.zeros(n, dtype=bool))


def test_taxon_fit_without_estimable_coefficient():
    """Missing standard error and P values; the presence part is unaffected."""
    data = make_data("one_group")
    reference = make_data("main")
    design = data.step1_design()
    offset = np.zeros(data.n)
    taxa = one_group_taxa()
    j = taxa["exposed_only"] - 1
    assert np.all(data.counts[data.exposure == 0, j] == 0)
    assert np.all(data.counts[data.exposure == 1, taxa["unexposed_only"] - 1] == 0)
    single = fit_taxon(data.counts[:, j], design, offset)
    both = fit_taxon(reference.counts[:, j], design, offset)
    assert both.ok and both.a1_estimable
    assert np.isfinite(both.se_a1) and np.isfinite(both.p_a1) and np.isfinite(both.p_a1_lrt)
    assert single.ok and single.a1_estimable is False
    for name in ("se_a1", "p_a1", "p_a1_lrt", "p_a1_wald"):
        assert np.isnan(getattr(single, name)), name
    for name in ("a1_hat", "delta1_hat", "sigma", "loglik_full", "loglik_no_abund"):
        assert np.isfinite(getattr(single, name)), name
    assert single.alpha is not None and np.all(np.isfinite(single.alpha))
    # A taxon that is not fitted has no estimable coefficient either.
    rare = np.zeros(data.n)
    rare[:3] = 5.0
    not_fitted = fit_taxon(rare, design, offset)
    assert not not_fitted.ok and not_fitted.a1_estimable is False
