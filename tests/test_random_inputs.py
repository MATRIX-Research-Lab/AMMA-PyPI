"""The random numbers of R.

``amma.rcompat`` generates the uniform numbers, normal numbers, permutations
and fold assignments of R for a given seed.  The values are compared with
values computed in R: uniform numbers to ``1e-15`` (they are the same 32-bit
integers scaled by the same constant), normal numbers exactly (the same
uniform numbers transformed by a transcription of the quantile function of
R), and integers exactly.
"""

import numpy as np

from amma import rcompat
from conftest import load, scalar


def test_uniform_numbers(record_agreement):
    worst = 0.0
    for case in load("random")["uniforms"]:
        stream = rcompat.RUniformStream(int(scalar(case["seed"])))
        values = np.concatenate([stream.uniform(7), stream(33)])
        worst = max(worst, float(np.max(np.abs(values - case["values"]))))
    record_agreement("random.uniform_numbers", worst)
    assert worst <= 1e-15


def test_permutations():
    for case in load("random")["permutations"]:
        n = int(scalar(case["n"]))
        stream = rcompat.RUniformStream(int(scalar(case["seed"])))
        assert np.array_equal(stream.permutation(n) + 1, np.atleast_1d(case["perm"]).astype(int))


def test_fold_assignments():
    for case in load("random")["folds"]:
        n = int(scalar(case["n"]))
        folds = rcompat.r_foldid(n, int(scalar(case["nfolds"])), int(scalar(case["seed"])))
        assert np.array_equal(folds, case["foldid"].astype(int))


def test_chunk_streams_are_seeded_by_chunk():
    source = rcompat.r_integration_uniforms(1)
    first = source(1)(5)
    assert np.array_equal(first, rcompat.RUniformStream(2).uniform(5))
    assert np.array_equal(source(1)(5), first)
    assert not np.array_equal(source(2)(5), first)


def test_normal_numbers():
    fx = load("effects")["normals"]
    stream = rcompat.RUniformStream(int(scalar(fx["seed"])))
    assert np.array_equal(stream.normal(2000), fx["values"])
    mixed = fx["mixed"]
    stream = rcompat.RUniformStream(int(scalar(mixed["seed"])))
    assert np.array_equal(stream.uniform(7), mixed["u"])
    assert np.array_equal(stream.normal(9), mixed["n"])
    assert np.array_equal(stream.uniform(3), mixed["u2"])
