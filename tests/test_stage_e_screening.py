"""Stage (e): exposure-side statistics, null scale, adaptive size, tested family.

The first test takes the Step-1 quantities R estimated as input, so that the
stage is compared on its own.  Tolerance: the statistics, the null scale (an
EM fit with a relative stopping rule of ``1e-8`` on the log-likelihood), the
retention thresholds (60 bisection steps) and the P values agree to ``1e-9``
(observed ``3e-12``); the sizes and the tested families agree exactly.

The second test takes the Step-1 fit computed in Python, and its tolerance is
that of stage (d) propagated through the statistics: ``1e-5`` on statistics
and thresholds and ``1e-4`` relative on P values, with identical sizes and
families.

The cases include a size given per part and the data set in which two taxa are
detected in one exposure group only.  The abundance statistic of such a taxon
is missing in both implementations, so the taxon is excluded from the null
scale, the adaptive size and the tested family of the abundance part and keeps
its prevalence statistic.
"""

import numpy as np
import pytest

from amma.screening import normalize_k, screen
from conftest import (
    load,
    max_abs_diff,
    max_rel_diff,
    one_group_taxa,
    scalar,
    step1_from_fixture,
)

CASES = {
    "main_mixture": ("main", {}),
    "main_mad": ("main", {"null_scale": "mad"}),
    "main_fixed5": ("main", {"k": 5}),
    "main_fixed100": ("main", {"k": 100}),
    "main_by_part": ("main", {"k": {"prevalence": 4, "abundance": 10}}),
    "one_group_mixture": ("one_group", {}),
    "one_group_fixed100": ("one_group", {"k": 100}),
    "main_level": ("main", {"k_level": 0.8, "k_min": 2, "k_max": 12}),
    "one_mad": ("one", {"null_scale": "mad"}),
    "conv_mixture": ("conv", {"k_min": 3}),
    "latent": ("latent", {"prevalence_statistic": "latent", "k_min": 4}),
}


def compare_screening(sc, ref, tol, p_tol):
    assert sc.k["abundance"] == int(scalar(ref["k"]["abundance"]))
    assert sc.k["prevalence"] == int(scalar(ref["k"]["prevalence"]))
    assert np.array_equal(sc.family["abundance"], np.asarray(ref["family"]["abund"], dtype=int))
    assert np.array_equal(sc.family["prevalence"], np.asarray(ref["family"]["prev"], dtype=int))
    tab = ref["table"]
    assert np.array_equal(sc.taxa, np.asarray(tab["j"], dtype=int))
    assert list(sc.parts) == list(tab["channel"])
    worst = {
        "statistics": max(
            max_abs_diff(sc.reference.statistics.abundance, ref["abundance"]),
            max_abs_diff(sc.reference.statistics.prevalence, ref["prevalence"]),
        ),
        "scale": max(
            abs(sc.reference.scale[part] - float(scalar(ref["scale"][part])))
            for part in ("abundance", "prevalence")
        ),
        "cutoff": max_abs_diff(sc.exposure["exposure_cutoff"], tab["exposure_cutoff"]),
        "p": max(
            max_rel_diff(sc.exposure[c], tab[c], floor=1e-300)
            for c in ("exposure_p_marginal", "exposure_p_conditional")
        ),
    }
    assert max_abs_diff(sc.exposure["exposure_scale"], tab["exposure_scale"]) <= tol
    if ref["cutoff"] is not None:
        assert sc.cutoff is not None
        for part in ("abundance", "prevalence"):
            ref_j = np.asarray(ref["cutoff"][part]["j"], dtype=int)
            assert sorted(sc.cutoff[part]) == sorted(ref_j.tolist())
            ours = np.array([sc.cutoff[part][int(j)] for j in ref_j])
            worst["cutoff"] = max(worst["cutoff"], max_abs_diff(ours, ref["cutoff"][part]["value"]))
    else:
        assert sc.cutoff is None
    assert worst["statistics"] <= tol
    assert worst["scale"] <= tol
    assert worst["cutoff"] <= tol
    assert worst["p"] <= p_tol
    return worst


@pytest.mark.parametrize("name", sorted(CASES))
def test_screening_from_reference_step1(name, record_agreement):
    step1_key, kwargs = CASES[name]
    ref = load("screening")[name]
    step1 = step1_from_fixture(load("step1")[step1_key])
    sc = screen(step1, **kwargs)
    worst = compare_screening(sc, ref, tol=1e-9, p_tol=1e-9)
    for key, value in worst.items():
        record_agreement(f"e.{key}", value)
    mixture = ref["mixture"]["abundance"]
    if mixture is not None:
        fitted = sc.reference.mixture["abundance"]
        assert fitted["K"] == int(scalar(mixture["K"]))
        assert abs(fitted["w0"] - float(scalar(mixture["w0"]))) <= 1e-9
    if name == "latent":
        cal = sc.reference.statistics.prevalence_calibration
        assert abs(cal["center"] - float(scalar(ref["calibration"]["center"]))) <= 1e-9
        assert abs(cal["width"] - float(scalar(ref["calibration"]["width"]))) <= 1e-9


def test_screening_from_python_step1(step1_main, record_agreement):
    ref = load("screening")["main_mixture"]
    worst = compare_screening(screen(step1_main), ref, tol=1e-5, p_tol=1e-4)
    for key, value in worst.items():
        record_agreement(f"e.end_to_end_{key}", value)


def test_screening_from_python_step1_one_group(step1_one_group, record_agreement):
    ref = load("screening")["one_group_mixture"]
    worst = compare_screening(screen(step1_one_group), ref, tol=1e-5, p_tol=1e-4)
    for key, value in worst.items():
        record_agreement(f"e.end_to_end_one_group_{key}", value)


@pytest.mark.parametrize("kwargs", [{}, {"k": 100}, {"null_scale": "mad"}])
def test_taxa_without_estimable_abundance_coefficient_are_not_screened(kwargs):
    """Missing abundance statistic; the prevalence part of the taxon is unaffected."""
    step1 = step1_from_fixture(load("step1")["one_group"])
    sc = screen(step1, **kwargs)
    stats = sc.reference.statistics
    taxa = np.array(sorted(one_group_taxa().values()))
    index = taxa - 1
    assert np.all(stats.ok[index])
    assert np.all(np.isnan(stats.abundance[index]))
    assert np.all(np.isfinite(stats.prevalence[index]))
    assert not np.any(np.isin(taxa, sc.family["abundance"]))
    assert np.all(np.isin(taxa, sc.family["prevalence"]))
    abundance_rows = sc.parts == "abundance"
    assert not np.any(np.isin(sc.taxa[abundance_rows], taxa))
    # Sizes and thresholds are computed from the finite statistics only.
    n_finite = int(np.sum(np.isfinite(stats.abundance)))
    assert n_finite == int(np.sum(step1.table["ok"] & step1.table["a1_estimable"]))
    assert sc.k["abundance"] <= max(n_finite - 1, 0) or "k" in kwargs
    assert sc.family["abundance"].size == min(sc.k["abundance"], n_finite)
    if sc.cutoff is not None:
        assert not any(int(j) in sc.cutoff["abundance"] for j in taxa)


def test_size_by_part():
    step1 = step1_from_fixture(load("step1")["main"])
    by_part = screen(step1, k={"prevalence": 4, "abundance": 10})
    assert by_part.k == {"abundance": 10, "prevalence": 4}
    assert by_part.family["abundance"].size == 10 and by_part.family["prevalence"].size == 4
    assert by_part.k_rule is None and by_part.cutoff is None
    one = screen(step1, k=8)
    both = screen(step1, k={"abundance": 8, "prevalence": 8})
    assert one.k == both.k == {"abundance": 8, "prevalence": 8}
    for part in ("abundance", "prevalence"):
        assert np.array_equal(one.family[part], both.family[part])
    for name, values in one.exposure.items():
        assert np.array_equal(values, both.exposure[name], equal_nan=True), name
    # The family of a part depends on the size of that part only.
    assert np.array_equal(by_part.family["abundance"], screen(step1, k=10).family["abundance"])
    assert np.array_equal(by_part.family["prevalence"], screen(step1, k=4).family["prevalence"])


def test_adaptive_threshold_is_the_retention_boundary():
    """A pair is retained just above its threshold and not retained just below it."""
    from amma._rmath import p_adjust_bh, pnorm

    step1 = step1_from_fixture(load("step1")["main"])
    sc = screen(step1, k_level=0.8, k_min=2, k_max=12)
    z = sc.reference.scaled("abundance")
    finite = np.flatnonzero(np.isfinite(z))
    az = np.abs(z[finite])
    taxa = sc.reference.statistics.j[finite]

    def retained(index, value):
        zz = az.copy()
        zz[index] = value
        p = 2.0 * pnorm(-zz)
        count = int(np.sum(p_adjust_bh(p) <= 0.8))
        size = max(0, min(max(2, min(12, count)), zz.size - 1))
        return 1 + int(np.sum(np.delete(zz, index) > value)) <= size

    for j, gamma in sc.cutoff["abundance"].items():
        index = int(np.flatnonzero(taxa == j)[0])
        assert retained(index, gamma * (1 + 1e-9))
        if gamma > 1e-12:
            assert not retained(index, gamma * (1 - 1e-9))


def test_normalize_k():
    assert normalize_k("adaptive") == "adaptive"
    assert normalize_k(8) == {"abundance": 8, "prevalence": 8}
    assert normalize_k(np.int64(3)) == {"abundance": 3, "prevalence": 3}
    assert normalize_k(8.0) == {"abundance": 8, "prevalence": 8}
    assert normalize_k({"prevalence": 4, "abundance": 10.0}) == {"abundance": 10, "prevalence": 4}
    assert all(type(size) is int for size in normalize_k(np.float64(8.0)).values())


@pytest.mark.parametrize(
    "k",
    [
        "largest",
        0,
        0.5,
        8.7,
        1.0000001,
        np.float64(2.5),
        -3,
        float("nan"),
        float("inf"),
        True,
        None,
        [8, 4],
        (8, 4),
        [8],
        np.array([8, 4]),
        {},
        {"abundance": 8},
        {"abundance": 8, "prevalence": 4, "other": 2},
        {"abund": 8, "prev": 4},
        {"abundance": 8, "prevalence": 0},
        {"abundance": 8, "prevalence": 4.5},
        {"abundance": float("inf"), "prevalence": 4},
        {"abundance": float("nan"), "prevalence": 4},
        {"abundance": "8", "prevalence": 4},
    ],
)
def test_invalid_k(k):
    step1 = step1_from_fixture(load("step1")["main"])
    with pytest.raises(ValueError, match="`k` must be"):
        normalize_k(k)
    with pytest.raises(ValueError, match="`k` must be"):
        screen(step1, k=k)
