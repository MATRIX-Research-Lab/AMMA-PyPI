"""Public interface: signatures, input checks, accessors and the convergence plot."""

import inspect

import numpy as np
import pytest

import amma
from amma._table import Table
from amma.data import as_data
from amma.procedure import _check_ordinal_coding, _fit, make_names
from conftest import load, make_data, scalar, step1_from_fixture

FIT_DEFAULTS = {
    "covariates": None,
    "alpha": 0.10,
    "offsets": None,
    "prevalence_statistic": "detection",
    "adjustment": "none",
    "pds_penalty": "formula",
    "step1_rounds": 2,
    "step1_tol": 1e-3,
    "step1_max_rounds": 50,
    "convergence_plot": False,
    "boxcox_lambda": 0.0,
    "taxon_names": None,
    "sample_names": None,
    "covariate_names": None,
}


def test_public_names_and_signatures():
    assert sorted(amma.__all__) == sorted(
        [
            "AmmaResult",
            "EffectsResult",
            "Table",
            "__version__",
            "effects",
            "fit",
            "plot_convergence",
        ]
    )
    parameters = inspect.signature(amma.fit).parameters
    assert list(parameters)[:5] == ["counts", "exposure", "outcome", "outcome_type", "covariates"]
    assert set(parameters) == set(FIT_DEFAULTS) | {
        "counts",
        "exposure",
        "outcome",
        "outcome_type",
        "seed",
    }
    for name, value in FIT_DEFAULTS.items():
        assert parameters[name].default == value, name
    assert parameters["seed"].default is inspect.Parameter.empty
    assert parameters["seed"].kind is inspect.Parameter.KEYWORD_ONLY
    eff = inspect.signature(amma.effects).parameters
    assert list(eff) == ["result", "contrast", "level", "draws", "seed"]
    assert eff["contrast"].default == (1, 0)
    assert eff["level"].default == 0.95
    assert eff["draws"].default == 200
    assert eff["seed"].default == 1


def _small(response="gaussian"):
    return make_data("small", response)


def _internal(data, response, **kwargs):
    step1 = step1_from_fixture(load("step1")["conv"])
    return _fit(
        data.counts,
        data.exposure,
        data.response,
        response,
        data.covariates,
        seed=1,
        step1=step1,
        **kwargs,
    )


def test_argument_validation():
    data = _small()
    common = (data.counts, data.exposure, data.response)
    with pytest.raises(ValueError, match="outcome_type"):
        amma.fit(*common, "survival", data.covariates, seed=1)
    with pytest.raises(ValueError, match="seed"):
        amma.fit(*common, "continuous", data.covariates, seed=1.5)
    with pytest.raises(TypeError):
        amma.fit(*common, "continuous", data.covariates)
    with pytest.raises(ValueError, match="alpha"):
        amma.fit(*common, "continuous", data.covariates, seed=1, alpha=1.5)
    with pytest.raises(ValueError, match="prevalence_statistic"):
        amma.fit(*common, "continuous", data.covariates, seed=1, prevalence_statistic="x")
    with pytest.raises(ValueError, match="step1_rounds"):
        amma.fit(*common, "continuous", data.covariates, seed=1, step1_rounds=0)
    with pytest.raises(ValueError, match="step1_tol"):
        amma.fit(
            *common, "continuous", data.covariates, seed=1, step1_rounds="convergence", step1_tol=0
        )
    with pytest.raises(ValueError, match="step1_max_rounds"):
        amma.fit(
            *common,
            "continuous",
            data.covariates,
            seed=1,
            step1_rounds="convergence",
            step1_max_rounds=1.9,
        )
    from amma.procedure import _check_rounds

    assert _check_rounds("convergence", 1e-3, 1.0) == ("convergence", 1e-3, 1)
    with pytest.raises(ValueError, match="offsets"):
        amma.fit(*common, "continuous", data.covariates, seed=1, offsets=np.zeros(3))
    for removed in (
        "k",
        "nfolds",
        "level",
        "null_scale",
        "step1",
        "foldid",
        "integration_uniforms",
        "count_anchor",
        "ordinal_variance",
        "pds_max",
    ):
        with pytest.raises(TypeError):
            amma.fit(*common, "continuous", data.covariates, seed=1, **{removed: None})


def test_adjustment_is_refused_for_other_outcomes():
    data = _small()
    binary = (data.response > np.median(data.response)).astype(float)
    with pytest.raises(ValueError, match="continuous outcome"):
        amma.fit(
            data.counts, data.exposure, binary, "binary", data.covariates, seed=1, adjustment="pds"
        )
    with pytest.raises(ValueError, match="adjustment"):
        amma.fit(
            data.counts,
            data.exposure,
            data.response,
            "continuous",
            data.covariates,
            seed=1,
            adjustment="pair",
        )


def test_counts_exposure_and_outcome_checks():
    data = _small()
    common = dict(seed=1)
    with pytest.raises(ValueError, match="transpose"):
        amma.fit(data.counts.T, data.exposure, data.response, "continuous", **common)
    with pytest.raises(ValueError, match="nonnegative"):
        amma.fit(-data.counts, data.exposure, data.response, "continuous", **common)
    with pytest.raises(ValueError, match="at least 10 samples"):
        amma.fit(data.counts[:8], data.exposure[:8], data.response[:8], "continuous", **common)
    with pytest.raises(ValueError, match="two distinct values"):
        amma.fit(data.counts, np.ones(data.n), data.response, "continuous", **common)
    with pytest.raises(ValueError, match="exactly two levels"):
        amma.fit(data.counts, np.array(["a", "b", "c"] * 20), data.response, "continuous", **common)
    with pytest.raises(ValueError, match="three distinct values"):
        amma.fit(data.counts, data.exposure, np.arange(data.n) % 2, "continuous", **common)
    with pytest.raises(ValueError, match="0 and 1"):
        amma.fit(data.counts, data.exposure, np.arange(data.n) % 3, "binary", **common)
    with pytest.raises(ValueError, match="both observed"):
        amma.fit(data.counts, data.exposure, np.ones(data.n, dtype=bool), "binary", **common)
    with pytest.raises(ValueError, match="three observed categories"):
        amma.fit(data.counts, data.exposure, np.arange(data.n) % 2, "ordinal", **common)
    with pytest.raises(ValueError, match="nonnegative integers"):
        amma.fit(data.counts, data.exposure, data.response, "count", **common)
    duplicated = [f"S{i + 1}" for i in range(data.n)]
    duplicated[1] = duplicated[0]
    with pytest.raises(ValueError, match="sample names"):
        amma.fit(
            data.counts,
            data.exposure,
            data.response,
            "continuous",
            sample_names=duplicated,
            **common,
        )


def test_pandas_response_length_and_offset_labels():
    pd = pytest.importorskip("pandas")
    from amma.procedure import _check_offsets

    data = _small()
    ids = [f"S{i}" for i in range(data.n)]
    frame = pd.DataFrame(data.counts, index=ids)
    args = (frame, data.exposure, data.response, "continuous", data.covariates)
    with pytest.raises(ValueError, match="one value per sample"):
        short = pd.Series([0, 1, 0], dtype="category")
        amma.fit(frame, data.exposure, short, "binary", seed=1)
    constant = pd.Categorical(np.ones(data.n), categories=[0, 1])
    with pytest.raises(ValueError, match="exactly two levels"):
        amma.fit(frame, data.exposure, constant, "binary", seed=1)
    offsets = np.arange(data.n, dtype=float)
    named = pd.Series(offsets, index=ids)
    np.testing.assert_array_equal(_check_offsets(named.iloc[::-1], data.n, ids), offsets)
    np.testing.assert_array_equal(_check_offsets(pd.Series(offsets), data.n, ids), offsets)
    for label in (ids[1], "no-such-sample"):
        bad = named.rename(index={ids[0]: label})
        with pytest.raises(ValueError, match="must uniquely match"):
            amma.fit(*args, seed=1, offsets=bad)


def test_make_names_and_covariate_names():
    assert make_names(["z", "y", "z", "body mass (kg)", "(Intercept)", "1st", "if", "a", "a"]) == [
        "z",
        "y",
        "z.1",
        "body.mass..kg.",
        "X.Intercept.",
        "X1st",
        "if.",
        "a",
        "a.1",
    ]
    from amma.procedure import _covariate_names

    assert _covariate_names(["z", "age", "m1", "y", "m1a", "x1"]) == [
        "z.1",
        "age",
        "m1.1",
        "y.1",
        "m1a",
        "x1",
    ]


def test_reserved_covariate_names_are_renamed_not_refused():
    """The internal data object refuses names that the public interface renames."""
    data = _small()
    common = (data.counts, data.exposure, data.response, "continuous")
    for reserved in ("z", "y", "(Intercept)", "m1", "m27"):
        with pytest.raises(ValueError, match="covariate names"):
            as_data(*common, covariates=data.covariates, covariate_names=[reserved, "age"])
    renamed = _covariate_names_of(["z", "m1"])
    assert renamed == ["z.1", "m1.1"]


def _covariate_names_of(names):
    from amma.procedure import _covariate_names

    return _covariate_names(names)


def test_pandas_inputs_are_converted():
    pd = pytest.importorskip("pandas")
    from amma.procedure import _check_covariates, _check_exposure, _check_outcome

    frame = pd.DataFrame(
        {
            "age": [1.0, 2.0, 3.0, 4.0],
            "sex": ["f", "m", "f", "m"],
            "smoker": [True, False, True, True],
        }
    )
    x, names = _check_covariates(frame, 4)
    assert names == ["age", "sexm", "smokerTRUE"]
    assert np.array_equal(x[:, 1], [0, 1, 0, 1]) and np.array_equal(x[:, 2], [1, 0, 1, 1])
    assert np.array_equal(_check_exposure(np.array(["ctrl", "trt", "ctrl"])), [0, 1, 0])
    assert np.array_equal(_check_exposure(np.array([True, False, True])), [1, 0, 1])
    ordered = pd.Categorical(
        ["low", "high", "mid", "low"], categories=["low", "mid", "high"], ordered=True
    )
    assert np.array_equal(_check_outcome(ordered, "ordinal", 4), [1, 3, 2, 1])
    # Numeric categories that are not coded 1, ..., K are recoded in their order.
    assert np.array_equal(_check_outcome(np.array([0, 2, 5, 2]), "ordinal", 4), [1, 2, 3, 2])
    assert np.array_equal(_check_outcome(np.array([0, 1, 2, 1]), "ordinal", 4), [1, 2, 3, 2])
    assert np.array_equal(_check_outcome(np.array(["no", "yes", "no"]), "binary", 3), [0, 1, 0])


def test_pandas_covariate_column_names_and_row_count():
    pd = pytest.importorskip("pandas")
    from amma.procedure import _check_covariates

    duplicate_names = pd.DataFrame([[1.0, 4.0], [2.0, 3.0]], columns=["age", "age"])
    x, names = _check_covariates(duplicate_names, 2)
    np.testing.assert_array_equal(x, duplicate_names.to_numpy())
    assert _covariate_names_of(names) == ["age", "age.1"]

    with pytest.raises(ValueError, match="one row per sample"):
        _check_covariates(pd.DataFrame({"group": ["a"]}), 2)


def test_ordinal_outcome_is_recoded():
    """An ordinal outcome coded 0, 1, 2 gives the fit of the same outcome coded 1, 2, 3."""
    data = _small("ordinal")
    assert np.array_equal(np.unique(data.response), [1.0, 2.0, 3.0])
    step1 = step1_from_fixture(load("step1")["conv"])
    first = _fit(
        data.counts, data.exposure, data.response, "ordinal", data.covariates, seed=1, step1=step1
    )
    from amma.procedure import _check_outcome

    recoded = _check_outcome(data.response - 1, "ordinal", data.n)
    assert np.array_equal(recoded, data.response)
    second = _fit(
        data.counts, data.exposure, recoded, "ordinal", data.covariates, seed=1, step1=step1
    )
    assert np.array_equal(first.table["p"], second.table["p"], equal_nan=True)
    # The internal procedure requires the coding 1, ..., K exactly.
    with pytest.raises(ValueError, match="coded 1"):
        _fit(
            data.counts,
            data.exposure,
            data.response - 1,
            "ordinal",
            data.covariates,
            seed=1,
            step1=step1,
        )
    _check_ordinal_coding(np.array([2.0, 1.0, 3.0, 3.0, 1.0]))
    for close in (3.0 + 1e-9, 3.0 - 1e-9, np.nextafter(3.0, 4.0)):
        with pytest.raises(ValueError, match="coded 1"):
            _check_ordinal_coding(np.array([1.0, 2.0, close]))


def test_accessors_and_representation():
    data = _small()
    res = _internal(data, "gaussian")
    tested = res.tested_pairs()
    assert tested.columns == [
        "taxon",
        "index",
        "part",
        "exposure_p_marginal",
        "exposure_scale",
        "exposure_cutoff",
        "exposure_p",
        "estimate",
        "se",
        "statistic",
        "outcome_p",
        "converged",
        "retained",
        "outcome_q",
        "reported",
    ]
    assert np.array_equal(tested["outcome_p"], res.table["p"], equal_nan=True)
    assert np.all(np.isnan(tested["outcome_q"][~tested["retained"]]))
    reported = res.reported_pairs()
    assert reported.nrow == int(np.sum(tested["reported"]))
    assert np.all(np.diff(reported["outcome_p"]) >= 0)
    taxa = res.taxon_table()
    assert taxa.columns == [
        "taxon",
        "index",
        "detections",
        "fitted",
        "abundance_estimate",
        "abundance_estimable",
        "abundance_p",
        "prevalence_estimate",
        "prevalence_p",
    ]
    assert taxa.nrow == data.d
    assert np.array_equal(taxa["prevalence_p"], res.step1.table["p_prev_obs"], equal_nan=True)
    assert res.sample_offsets().shape == (data.n,)
    record = res.convergence_record()
    assert set(record) == {"rounds", "rule", "iterations", "tolerance", "converged", "last_change"}
    summary = res.summary()
    assert summary.columns == [
        "part",
        "tested",
        "null_scale",
        "retained",
        "reported",
        "not_converged",
    ]
    assert int(np.sum(summary["tested"])) == tested.nrow
    text = repr(res)
    assert text.startswith("AmmaResult: continuous outcome")
    assert "Tested pairs:" in text and "Level 0.1:" in text


def test_latent_statistic_in_the_taxon_table():
    data = _small("count")
    step1 = step1_from_fixture(load("step1")["latent"])
    res = _fit(
        data.counts,
        data.exposure,
        data.response,
        "count",
        data.covariates,
        seed=1,
        step1=step1,
        offsets=load("step1")["latent_values"],
        prevalence_statistic="latent",
    )
    taxa = res.taxon_table()
    lrt = np.asarray(step1.table["p_delta1_lrt"], dtype=float)
    wald = np.asarray(step1.table["p_delta1_wald"], dtype=float)
    assert np.array_equal(
        taxa["prevalence_p"], np.where(np.isfinite(lrt), lrt, wald), equal_nan=True
    )
    assert np.array_equal(taxa["prevalence_estimate"], step1.table["delta1_hat"], equal_nan=True)
    assert res.convergence_record()["rule"] == "supplied"
    assert "Presence statistic: latent presence" in repr(res)


def test_supplied_offsets_are_matched_by_name():
    pd = pytest.importorskip("pandas")
    from amma.procedure import _check_offsets

    names = ["a", "b", "c"]
    series = pd.Series([3.0, 1.0, 2.0], index=["c", "a", "b"])
    assert np.array_equal(_check_offsets(series, 3, names), [1.0, 2.0, 3.0])
    assert np.array_equal(_check_offsets(np.array([3.0, 1.0, 2.0]), 3, names), [3.0, 1.0, 2.0])


def test_effects_argument_checks():
    data = _small()
    res = _internal(data, "gaussian")
    with pytest.raises(ValueError, match="AmmaResult"):
        amma.effects(None)
    with pytest.raises(ValueError, match="level"):
        amma.effects(res, level=1.0)
    with pytest.raises(ValueError, match="draws"):
        amma.effects(res, draws=0)
    with pytest.raises(ValueError, match="contrast"):
        amma.effects(res, contrast=(1.0, float("nan")))


def test_table():
    table = Table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert table.nrow == 3 and table.columns == ["a", "b"] and len(table) == 2
    assert table.subset(np.array([True, False, True]))["b"].tolist() == ["x", "z"]
    assert table.with_columns(c=[0.0, 1.0, 2.0]).columns == ["a", "b", "c"]
    assert table.to_dict() == {"a": [1, 2, 3], "b": ["x", "y", "z"]}
    assert repr(table).splitlines()[0].split() == ["a", "b"]
    with pytest.raises(ValueError):
        Table({"a": [1, 2], "b": [1, 2, 3]})


def test_plot_convergence(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ref = load("step1")["conv"]
    step1 = step1_from_fixture(ref)
    diag = ref["iteration_diagnostics"]
    step1.iteration_diagnostics = Table(diag)
    step1.convergence = {
        "rule": "convergence",
        "iterations": int(scalar(ref["convergence"]["iterations"])),
        "tolerance": float(scalar(ref["convergence"]["tolerance"])),
        "max_iterations": 50,
        "last_change": float(scalar(ref["convergence"]["last_change"])),
        "converged": True,
    }
    curves = amma.plot_convergence(step1)
    assert curves.columns == ["iteration", "max_offset_change", "residual_rmse", "penalized_nll"]
    assert curves.nrow == np.asarray(diag["iteration"]).size
    import matplotlib.pyplot as plt

    figure = plt.gcf()
    assert len(figure.axes) == 2
    assert "reached after" in figure.texts[0].get_text()
    target = tmp_path / "convergence.png"
    figure.savefig(target)
    assert target.stat().st_size > 0
    plt.close(figure)

    supplied = step1_from_fixture(load("step1")["supplied"])
    with pytest.raises(ValueError, match="no record"):
        amma.plot_convergence(supplied)


def test_public_fit_reproduces_r():
    """The public entry point with its default random numbers gives the values of R.

    Count outcome with supplied offsets and the latent-presence statistic;
    Step 1 is computed in Python, so the tolerances are those of the complete
    procedure.  The covariate names are changed as R changes them, which does
    not change the fit.
    """
    from test_stage_fg_step2_step3 import compare_fit

    fx = load("step2")["small"]
    seed = int(scalar(fx["seed"]))
    data = make_data("small", "count")
    res = amma.fit(
        data.counts,
        data.exposure,
        data.response,
        "count",
        data.covariates,
        seed=seed,
        offsets=load("step1")["latent_values"],
        prevalence_statistic="latent",
        taxon_names=data.taxon_names,
        covariate_names=["z", "age"],
    )
    compare_fit(res, fx["count_latent"], tol=1e-5, p_tol=1e-4)
    assert res.data.covariate_names == ("z.1", "age")
    assert res.convergence_record()["rule"] == "supplied"
    reported = np.asarray(res.table["reported"], dtype=bool)
    assert sorted(res.reported_pairs()["taxon"]) == sorted(
        data.taxon_names[j - 1] for j in res.table["j"][reported]
    )
