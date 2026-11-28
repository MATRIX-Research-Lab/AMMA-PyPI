"""Stage (a): the taxon likelihood and its derivatives at fixed parameter vectors.

Tolerances.  The objective, its gradient and the per-sample score are closed
forms, so the difference from R is rounding error in the elementary functions
and in the order of summation: relative ``1e-12`` (observed below ``1e-14``).
The Hessian is a central difference of the gradient with step ``1e-3``, which
divides the rounding error of the gradient by ``2e-3``: relative ``1e-8``
(observed ``6e-11``).
"""

import numpy as np

from amma.step1 import TaxonLikelihood, taxon_nll, taxon_nll_gradient
from conftest import load, make_data, scalar


def _scaled(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1.0, np.abs(b))))


def test_likelihood_gradient_score_hessian(record_agreement):
    fx = load("likelihood")
    data = make_data("main")
    design = data.step1_design()
    worst = {"nll": 0.0, "gradient": 0.0, "score": 0.0, "hessian": 0.0}
    for case in fx["cases"]:
        j = int(scalar(case["j"])) - 1
        offset = np.zeros(data.n) if case["offset"][0] == "zero" else fx["fixed_offset"]
        lik = TaxonLikelihood(data.counts[:, j], design, offset)
        theta = case["theta"]
        worst["nll"] = max(worst["nll"], _scaled(lik.nll(theta), scalar(case["nll"])))
        worst["gradient"] = max(worst["gradient"], _scaled(lik.gradient(theta), case["gradient"]))
        worst["score"] = max(worst["score"], _scaled(lik.score(theta), case["score"]))
        worst["hessian"] = max(worst["hessian"], _scaled(lik.hessian(theta), case["hessian"]))
    for name, value in worst.items():
        record_agreement(f"a.{name}", value)
    assert worst["nll"] <= 1e-12
    assert worst["gradient"] <= 1e-12
    assert worst["score"] <= 1e-12
    assert worst["hessian"] <= 1e-8


def test_score_sums_to_gradient():
    fx = load("likelihood")
    data = make_data("main")
    design = data.step1_design()
    case = fx["cases"][1]
    j = int(scalar(case["j"])) - 1
    lik = TaxonLikelihood(data.counts[:, j], design, np.zeros(data.n))
    theta = case["theta"]
    q = lik.q
    prior = np.zeros(2 * q + 1)
    prior[1:q] = theta[1:q] / 25.0
    np.testing.assert_allclose(
        lik.score(theta).sum(axis=0) - prior, -lik.gradient(theta), rtol=0, atol=1e-10
    )


def test_function_interface_matches_class():
    fx = load("likelihood")
    data = make_data("main")
    design = data.step1_design()
    case = fx["cases"][0]
    j = int(scalar(case["j"])) - 1
    offset = np.zeros(data.n)
    lik = TaxonLikelihood(data.counts[:, j], design, offset)
    assert taxon_nll(case["theta"], data.counts[:, j], design, offset) == lik.nll(case["theta"])
    gradient = taxon_nll_gradient(case["theta"], data.counts[:, j], design, offset)
    assert gradient.shape == (2 * design.shape[1] + 1,)
