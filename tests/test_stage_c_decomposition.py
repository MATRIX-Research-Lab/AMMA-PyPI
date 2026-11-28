"""Stage (c): the two-way decomposition of the residuals under the restriction.

Tolerance.  The decomposition is a fixed sequence of means and one weighted
least-squares projection per sweep, so the difference from R is rounding
error: ``1e-12`` (observed ``5e-16``), with the same number of sweeps.
"""

import numpy as np

from amma._table import Table
from amma.step1 import (
    Step1Fit,
    TaxonFit,
    detected_residuals,
    two_way_decompose,
    weighted_projection,
)
from conftest import load, make_data, max_abs_diff, scalar


def test_two_way_decomposition(record_agreement):
    fx = load("decomposition")
    dec = two_way_decompose(fx["residual_matrix"], fx["design"])
    assert dec.iterations == int(scalar(fx["iterations"]))
    d_s = max_abs_diff(dec.sample_effects, fx["s_hat"])
    d_c = max_abs_diff(dec.taxon_effects, fx["c_hat"])
    record_agreement("c.sample_effects", d_s)
    record_agreement("c.taxon_effects", d_c)
    assert d_s <= 1e-12
    assert d_c <= 1e-12
    m = np.isfinite(fx["residual_matrix"]).sum(axis=1)
    restriction = fx["design"].T @ (m * dec.sample_effects)
    assert np.max(np.abs(restriction)) <= 1e-8


def test_weighted_projection(record_agreement):
    fx = load("decomposition")
    pr = fx["projection"]
    diff = max_abs_diff(weighted_projection(pr["s"], fx["design"], pr["m"]), pr["value"])
    record_agreement("c.weighted_projection", diff)
    assert diff <= 1e-12


def test_residual_matrix_from_reference_fits(record_agreement):
    """Residuals of the detected log counts, from the coefficients R estimated."""
    fx = load("decomposition")
    data = make_data("main")
    fits = []
    for f in fx["first_fits"].values():
        if not bool(f["ok"][0]):
            fits.append(TaxonFit(False, "", int(f["n_pos"][0])))
        else:
            fits.append(
                TaxonFit(
                    True,
                    "ok",
                    int(f["n_pos"][0]),
                    alpha=f["alpha"],
                    delta=f["delta"],
                    sigma=float(f["sigma"][0]),
                )
            )
    step1 = Step1Fit(Table({}), fits, np.zeros(data.n), data.n, data.d)
    diff = max_abs_diff(detected_residuals(data, step1), fx["residual_matrix"])
    record_agreement("c.residual_matrix", diff)
    assert diff <= 1e-10
