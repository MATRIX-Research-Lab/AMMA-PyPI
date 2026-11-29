"""Shared fixtures: the values computed with the R package AMMA (``tests/fixtures``)."""

from __future__ import annotations

import json
import os
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import amma  # noqa: E402,F401
from amma.data import AmmaData, as_data  # noqa: E402
from amma.step1 import Step1Fit, fit_step1  # noqa: E402

FIXTURE_DIR = Path(__file__).parent / "fixtures"
_SPECIAL = {"NA": np.nan, "NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}


def _vector(values: list[Any]) -> np.ndarray:
    if not values:
        return np.zeros(0)
    if all(isinstance(v, bool) for v in values):
        return np.array(values, dtype=bool)
    if any(isinstance(v, bool) for v in values):
        return np.array([None if v == "NA" else v for v in values], dtype=object)
    if all(isinstance(v, (int, float)) or v in _SPECIAL for v in values):
        return np.array([_SPECIAL.get(v, v) if isinstance(v, str) else v for v in values], float)
    return np.array(values, dtype=object)


def decode(obj: Any) -> Any:
    """Convert the JSON representation written by the fixture script."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        if obj.get("__matrix__"):
            return _vector(obj["data"]).reshape(obj["dim"], order="F")
        if obj.get("__dataframe__"):
            return {k: decode(v) for k, v in obj["columns"].items()}
        return {k: decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if any(isinstance(v, (dict, list)) for v in obj):
            return [decode(v) for v in obj]
        return _vector(obj)
    return obj


@cache
def load(name: str) -> Any:
    """Load one fixture file, or skip the test when it has not been generated."""
    path = FIXTURE_DIR / f"{name}.json"
    if not path.exists():
        pytest.skip(f"fixture {name}.json has not been generated")
    with path.open(encoding="utf-8") as handle:
        return decode(json.load(handle))


def scalar(value: Any) -> Any:
    """First element of a length-one fixture array."""
    arr = np.asarray(value)
    return arr.reshape(-1)[0]


def flag(values: Any) -> np.ndarray:
    """Logical fixture values as booleans; a missing value of R is ``False``."""
    return np.array([v is True or v is np.True_ for v in np.atleast_1d(values)], dtype=bool)


def make_data(which: str, response_type: str = "gaussian") -> AmmaData:
    """Data object of the fixture data set ``which`` for one response type."""
    d = load("data")[which]
    return as_data(
        d["O"],
        d["z"],
        d["y"][response_type],
        response_type,
        covariates=d["x"],
        taxon_names=list(d["taxon_names"]),
        sample_names=list(d["sample_names"]),
        covariate_names=list(d["covariate_names"]),
    )


def max_abs_diff(a: Any, b: Any) -> float:
    """Largest absolute difference, with matching missing values required."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 1 and b.size == 1:
        a, b = a.reshape(1), b.reshape(1)
    assert a.shape == b.shape, f"shape {a.shape} != {b.shape}"
    nan_a = np.isnan(a)
    nan_b = np.isnan(b)
    assert np.array_equal(nan_a, nan_b), "missing values do not match"
    if np.all(nan_a):
        return 0.0
    inf = np.isinf(a) | np.isinf(b)
    assert np.array_equal(a[inf], b[inf]), "infinite values do not match"
    keep = ~nan_a & ~inf
    return float(np.max(np.abs(a[keep] - b[keep]))) if np.any(keep) else 0.0


def max_rel_diff(a: Any, b: Any, floor: float = 0.0) -> float:
    """Largest difference relative to ``max(|b|, floor)``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 1 and b.size == 1:
        a, b = a.reshape(1), b.reshape(1)
    assert a.shape == b.shape, f"shape {a.shape} != {b.shape}"
    nan_a = np.isnan(a)
    assert np.array_equal(nan_a, np.isnan(b)), "missing values do not match"
    keep = ~nan_a
    if not np.any(keep):
        return 0.0
    scale = np.maximum(np.abs(b[keep]), floor)
    scale = np.where(scale == 0, 1.0, scale)
    return float(np.max(np.abs(a[keep] - b[keep]) / scale))


@pytest.fixture(scope="session")
def record_agreement() -> Any:
    """Collect the largest observed differences per stage for the agreement report."""
    records: dict[str, float] = {}

    def _record(label: str, value: float) -> None:
        records[label] = max(records.get(label, 0.0), float(value))

    yield _record
    out = os.environ.get("AMMA_AGREEMENT_REPORT")
    if out:
        with open(out, "w", encoding="utf-8") as handle:
            for label in sorted(records):
                handle.write(f"{label}\t{records[label]:.3e}\n")


def step1_from_fixture(ref: dict[str, Any]) -> Step1Fit:
    """Step-1 fit object holding the values of the R fit ``ref``."""
    from amma._table import Table
    from amma.step1 import TaxonFit

    columns: dict[str, Any] = {}
    for name, values in ref["table"].items():
        if name in ("ok", "conv", "prev_obs_conv"):
            columns[name] = np.asarray(values, dtype=bool)
        elif name == "a1_estimable":
            columns[name] = flag(values)
        elif name in ("j", "n_pos"):
            columns[name] = np.asarray(values, dtype=int)
        else:
            columns[name] = values
    fits = []
    reference_fits = ref["fits"]
    if isinstance(reference_fits, dict):
        reference_fits = list(reference_fits.values())
    for f in reference_fits:
        if not bool(f["ok"][0]):
            fits.append(TaxonFit(False, str(f["reason"][0]), int(f["n_pos"][0])))
            continue
        fits.append(
            TaxonFit(
                ok=True,
                reason="ok",
                n_pos=int(f["n_pos"][0]),
                conv=bool(f["conv"][0]),
                delta=np.asarray(f["delta"], dtype=float),
                alpha=np.asarray(f["alpha"], dtype=float),
                sigma=float(f["sigma"][0]),
                a1_estimable=bool(flag(f["a1_estimable"])[0]),
            )
        )
    offsets = np.asarray(ref["sample_offset"], dtype=float)
    return Step1Fit(
        table=Table(columns),
        fits=fits,
        offsets=offsets,
        n=offsets.size,
        d=len(fits),
        offset_source=str(ref["sample_bias"][0]),
    )


def unbounded_likelihood_taxa(data: AmmaData) -> np.ndarray:
    """Taxa whose detected counts are all equal.

    At offsets equal to zero the abundance part of such a taxon fits the
    detected log counts exactly, the likelihood increases without bound as the
    scale decreases, and the value at which the optimizer stops is determined
    by rounding error in R and in Python alike.
    """
    out = np.zeros(data.d, dtype=bool)
    for j in range(data.d):
        col = data.counts[:, j]
        pos = col[col > 0]
        out[j] = pos.size >= 5 and pos.size < data.n and np.unique(pos).size == 1
    return out


@pytest.fixture(scope="session")
def step1_main() -> Step1Fit:
    """Python Step-1 fit of the main data set with the default arguments."""
    return fit_step1(make_data("main"))


@pytest.fixture(scope="session")
def step1_one_group() -> Step1Fit:
    """Python Step-1 fit of the data set with taxa detected in one exposure group only."""
    return fit_step1(make_data("one_group"))


@pytest.fixture(scope="session")
def step1_one_group_supplied() -> Step1Fit:
    """Python Step-1 fit of the same data set at the offsets estimated by R."""
    return fit_step1(make_data("one_group"), offsets=load("step1")["one_group"]["sample_offset"])


def one_group_taxa() -> dict[str, int]:
    """One-based indices of the taxa detected in one exposure group only."""
    taxa = load("data")["one_group"]["one_group_taxa"]
    return {key: int(scalar(value)) for key, value in taxa.items()}


def coefficient_differences(fit: Any, ref: dict[str, Any]) -> tuple[float, float]:
    """Differences of the coefficients of one taxon fit from R.

    Returns the largest absolute difference and the largest difference in
    units of the standard error of the coefficient (from the inverse Hessian
    of the Python fit), after an absolute allowance of ``1e-6``.  The optimizer
    stops when the objective changes by less than ``1.5e-8`` in relative terms,
    so a coefficient is determined by the algorithm up to a fraction of its
    standard error, not up to an absolute amount: a coefficient with a large
    standard error lies in a flat direction of the objective.

    For a taxon whose abundance exposure coefficient is not estimable, the
    objective is constant along a direction of the parameter space (for a
    taxon detected in one exposure group only, the intercept and the exposure
    coefficient of the abundance part are not separately identified), the
    Hessian ``H`` is singular and the standard errors do not exist.  The
    difference ``d`` beyond the absolute allowance is then measured as
    ``sqrt(d' H d)``, which equals the difference in standard-error units for
    an identified coefficient and is zero along the direction that the data
    do not identify.
    """
    theta_ref = np.concatenate([ref["delta"], ref["alpha"], np.log(ref["sigma"])])
    diff = np.abs(fit.theta - theta_ref)
    if not fit.a1_estimable:
        excess = np.sign(fit.theta - theta_ref) * np.maximum(diff - 1e-6, 0.0)
        distance = float(np.sqrt(max(float(excess @ fit.hessian @ excess), 0.0)))
        return float(np.max(diff)), distance
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(np.linalg.inv(fit.hessian)))
    se = np.where(np.isfinite(se), se, 0.0)
    units = np.maximum(diff - 1e-6, 0.0) / np.maximum(se, 1e-300)
    return float(np.max(diff)), float(np.max(units))


def standard_error_difference(a: Any, b: Any, *, relative_tolerance: float = 1e-5) -> float:
    """Largest relative difference of the standard errors of identified coefficients.

    A standard error above ``1e3`` belongs to a coefficient that the data do
    not identify: the Hessian is then singular up to rounding error, and its
    inverse, when it exists numerically, is not determined (observed relative
    differences from ``4e-5`` to ``1e-2`` at standard errors of ``3e6``).  For
    such a coefficient the function requires only that both implementations
    report a standard error above ``1e3``.  The other standard errors are
    compared at ``relative_tolerance``; the returned value is the largest
    relative difference divided by that tolerance, so a value of at most one is
    agreement.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), "missing values do not match"
    keep = ~np.isnan(b)
    if not np.any(keep):
        return 0.0
    a, b = a[keep], b[keep]
    large = (np.abs(a) > 1e3) | (np.abs(b) > 1e3)
    assert np.all((np.abs(a[large]) > 1e3) & (np.abs(b[large]) > 1e3))
    if np.all(large):
        return 0.0
    rel = np.abs(a[~large] - b[~large]) / np.maximum(np.abs(b[~large]), 1e-6)
    return float(np.max(rel / relative_tolerance))
