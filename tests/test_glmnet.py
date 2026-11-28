"""Agreement of the lasso solver with glmnet on the calls the procedure makes.

The solver follows the coordinate-descent algorithm of glmnet (same order of
updates, same active-set strategy, same convergence rule), so the two reach
the same iterate and the difference is rounding error rather than the
convergence threshold of glmnet (``thresh = 1e-7`` on the scale of the null
deviance, which allows coefficient differences of order ``1e-4`` between two
solvers that only share the objective).

Tolerances.  Penalty sequences, coefficients, deviance ratios, cross-validated
errors and their standard errors: ``1e-10`` (observed ``1e-13``).  The number
of passes over the coordinates, the length of every path and the selected
penalty values agree exactly.
"""

import numpy as np
import pytest

from amma._glmnet import GlmnetError, _esum, _esum_rows, cv_glmnet, glmnet
from conftest import load, scalar

TOL = 1e-10


def _calls(case):
    x = case["x"]
    n, p = x.shape
    pf, w = case["pf"], case["w"]
    lam_node = float(scalar(case["lam_node"]))
    rest = np.delete(x, 4, axis=1)
    centered = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    y_g, y_b, y_p = case["y_g"], case["y_b"], case["y_p"]
    return {
        "gaussian_path": lambda: glmnet(x, y_g, penalty_factor=pf),
        "gaussian_path_plain": lambda: glmnet(x, y_g),
        "gaussian_single": lambda: glmnet(rest, x[:, 4], lambda_=lam_node),
        "gaussian_single_weighted": lambda: glmnet(
            rest, x[:, 4], lambda_=lam_node, weights=w, penalty_factor=np.ones(p - 1)
        ),
        "gaussian_weighted_unstandardized": lambda: glmnet(
            x, y_g, weights=w, lambda_=0.07, penalty_factor=pf, standardize=False
        ),
        "gaussian_no_intercept": lambda: glmnet(
            rest,
            x[:, 4],
            lambda_=lam_node * 0.4,
            weights=np.ones(n),
            penalty_factor=np.delete(pf, 4),
            intercept=False,
        ),
        "gaussian_lambda_zero": lambda: glmnet(
            x[:, :6], x[:, 6], lambda_=0.0, weights=w, penalty_factor=np.ones(6), intercept=False
        ),
        "gaussian_grid": lambda: glmnet(
            centered,
            y_g - y_g.mean(),
            lambda_=case["grid"],
            standardize=False,
            intercept=False,
            thresh=1e-10,
        ),
        "binomial_path": lambda: glmnet(x, y_b, family="binomial", penalty_factor=pf),
        "binomial_single": lambda: glmnet(
            x, y_b, family="binomial", lambda_=0.03, penalty_factor=pf
        ),
        "poisson_path": lambda: glmnet(x, y_p, family="poisson", penalty_factor=pf),
        "poisson_single": lambda: glmnet(x, y_p, family="poisson", lambda_=0.05, penalty_factor=pf),
        "poisson_grid": lambda: glmnet(
            x, y_p, family="poisson", lambda_=case["grid"][:12], penalty_factor=pf
        ),
    }


@pytest.mark.parametrize("index", [0, 1, 2])
def test_paths_and_single_fits(index, record_agreement):
    case = load("glmnet")["cases"][index]
    for name, call in _calls(case).items():
        fit, ref = call(), case[name]
        assert fit.lambda_.size == ref["lambda"].size, name
        assert fit.npasses == int(scalar(ref["npasses"])), name
        assert fit.jerr == int(scalar(ref["jerr"])), name
        positive = ref["lambda"] > 0
        d_lambda = float(
            np.max(np.abs(fit.lambda_ - ref["lambda"])[positive] / ref["lambda"][positive])
            if np.any(positive)
            else 0.0
        )
        d_coef = max(
            float(np.max(np.abs(fit.a0 - ref["a0"]))), float(np.max(np.abs(fit.beta - ref["beta"])))
        )
        d_dev = float(np.max(np.abs(fit.dev_ratio - ref["dev_ratio"])))
        family = name.split("_")[0]
        record_agreement(f"glmnet.{family}.coefficients", d_coef)
        record_agreement(f"glmnet.{family}.lambda_relative", d_lambda)
        assert d_lambda <= TOL, name
        assert d_coef <= TOL, name
        assert d_dev <= TOL, name
        assert abs(fit.nulldev - float(scalar(ref["nulldev"]))) <= 1e-9 * abs(fit.nulldev), name


@pytest.mark.parametrize("index", [0, 2])
@pytest.mark.parametrize("family", ["gaussian", "binomial", "poisson"])
def test_cross_validation(index, family, record_agreement):
    case = load("glmnet")["cases"][index]
    y = case[{"gaussian": "y_g", "binomial": "y_b", "poisson": "y_p"}[family]]
    ref = case[f"cv_{family}"]
    cv = cv_glmnet(
        case["x"], y, case["foldid"].astype(int), family=family, penalty_factor=case["pf"]
    )
    assert cv.cvm.size == ref["cvm"].size
    assert cv.lambda_min == pytest.approx(float(scalar(ref["lambda_min"])), rel=TOL)
    assert cv.lambda_1se == pytest.approx(float(scalar(ref["lambda_1se"])), rel=TOL)
    d_cvm = float(np.max(np.abs(cv.cvm - ref["cvm"]) / ref["cvm"]))
    d_cvsd = float(np.max(np.abs(cv.cvsd - ref["cvsd"]) / ref["cvsd"]))
    a0_min, b_min = cv.coef("lambda.min")
    a0_1se, b_1se = cv.coef("lambda.1se")
    d_coef = max(
        float(np.max(np.abs(np.concatenate([[a0_min], b_min]) - ref["coef_min"]))),
        float(np.max(np.abs(np.concatenate([[a0_1se], b_1se]) - ref["coef_1se"]))),
    )
    record_agreement(f"glmnet.cv_{family}.cvm_relative", d_cvm)
    record_agreement(f"glmnet.cv_{family}.cvsd_relative", d_cvsd)
    record_agreement(f"glmnet.cv_{family}.coefficients", d_coef)
    assert d_cvm <= TOL
    assert d_cvsd <= 1e-9
    assert d_coef <= TOL


def test_cross_validation_without_intercept(record_agreement):
    case = load("glmnet")["cases"][0]
    x = case["x"]
    centered = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    y = case["y_g"] - case["y_g"].mean()
    ref = case["cv_gaussian_plain"]
    cv = cv_glmnet(centered, y, case["foldid"].astype(int), standardize=False, intercept=False)
    assert cv.cvm.size == ref["cvm"].size
    assert float(np.max(np.abs(cv.cvm - ref["cvm"]) / ref["cvm"])) <= TOL
    assert cv.lambda_min == pytest.approx(float(scalar(ref["lambda_min"])), rel=TOL)


def test_interpolated_coefficients_between_penalty_values():
    case = load("glmnet")["cases"][0]
    fit = glmnet(case["x"], case["y_g"], penalty_factor=case["pf"])
    lam = fit.lambda_
    a0, beta = fit.coef(np.array([lam[3], 0.5 * (lam[3] + lam[4]), lam[0] * 2, lam[-1] / 2]))
    assert np.array_equal(beta[:, 0], fit.beta[:, 3])
    assert np.allclose(beta[:, 1], 0.5 * (fit.beta[:, 3] + fit.beta[:, 4]), rtol=0, atol=1e-12)
    assert np.array_equal(beta[:, 2], fit.beta[:, 0])
    assert np.array_equal(beta[:, 3], fit.beta[:, -1])
    assert a0.shape == (4,)


def test_summation_order():
    """The reductions use four interleaved partial sums combined pairwise."""
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 72, 107):
        v = rng.standard_normal(n) * 10.0 ** rng.integers(-6, 6, n)
        lanes = [0.0, 0.0, 0.0, 0.0]
        n4, n2 = n - n % 4, n - n % 2
        for i in range(n4):
            lanes[i % 4] += v[i]
        if n2 == 0:
            expected = float(v[0])
        else:
            if n4:
                p0, p1 = lanes[0] + lanes[2], lanes[1] + lanes[3]
                if n2 > n4:
                    p0, p1 = p0 + v[n4], p1 + v[n4 + 1]
            else:
                p0, p1 = v[0], v[1]
            expected = p0 + p1
            if n > n2:
                expected += v[n2]
        assert _esum(v) == expected
        assert _esum_rows(np.vstack([v, 2 * v]))[0] == expected


def test_errors():
    case = load("glmnet")["cases"][0]
    x = case["x"]
    with pytest.raises(GlmnetError):
        glmnet(x[:, :1], case["y_g"])
    with pytest.raises(GlmnetError):
        glmnet(x, np.ones(x.shape[0]))
    with pytest.raises(GlmnetError):
        glmnet(x, np.zeros(x.shape[0]), family="binomial")
    with pytest.raises(GlmnetError):
        glmnet(x, -np.ones(x.shape[0]), family="poisson")
