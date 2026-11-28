"""Random numbers of R.

The procedure has three random inputs: the fold assignment of Step 2, the
uniform numbers behind the Monte Carlo draws of the binary and ordinal
outcome models, and the uniform and normal numbers of the Monte Carlo
integration of the effect estimates.  This module generates the values that
R generates for a given seed (the Mersenne-Twister generator with the seeding
of ``set.seed``, R's conversion to the unit interval, rejection sampling for
``sample``, and inversion for ``rnorm``), so that an analysis gives the
results of the R package AMMA for the same seed.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ._rmath import qnorm

FloatArray = NDArray[np.float64]

_I2_32M1 = 2.328306437080797e-10
_MT_SCALE = 2.3283064365386963e-10


class RUniformStream:
    """Uniform random numbers of R after ``set.seed(seed)``.

    Parameters
    ----------
    seed : int
        The seed passed to ``set.seed``.
    """

    def __init__(self, seed: int) -> None:
        state = int(seed) & 0xFFFFFFFF
        for _ in range(50):
            state = (69069 * state + 1) & 0xFFFFFFFF
        key = np.empty(624, dtype=np.uint32)
        # The first value of the sequence is the position of the generator,
        # which R replaces by 624; the next 624 values are its state.
        state = (69069 * state + 1) & 0xFFFFFFFF
        for j in range(624):
            state = (69069 * state + 1) & 0xFFFFFFFF
            key[j] = state
        self._bits = np.random.MT19937()
        self._bits.state = {"bit_generator": "MT19937", "state": {"key": key, "pos": 624}}

    def uniform(self, size: int) -> FloatArray:
        """The next ``size`` values of ``runif``."""
        raw = self._bits.random_raw(int(size)).astype(np.float64)
        u = raw * _MT_SCALE
        u = np.where(u <= 0.0, 0.5 * _I2_32M1, u)
        return np.where(1.0 - u <= 0.0, 1.0 - 0.5 * _I2_32M1, u)

    __call__ = uniform

    def normal(self, size: int) -> FloatArray:
        """The next ``size`` values of ``rnorm`` (inversion, R's default).

        Every value uses two uniform numbers ``u1, u2``: ``qnorm((floor(2^27
        u1) + u2) / 2^27)``.
        """
        size = int(size)
        u = self.uniform(2 * size).reshape(size, 2)
        big = 134217728.0
        return qnorm((np.floor(big * u[:, 0]) + u[:, 1]) / big)

    def index(self, n: int) -> int:
        """A uniform integer in ``0, ..., n - 1`` by R's rejection sampling."""
        if n <= 0:
            return 0
        bits = int(math.ceil(math.log2(n)))
        while True:
            v = 0
            for _ in range(0, bits + 1, 16):
                v = 65536 * v + int(math.floor(float(self.uniform(1)[0]) * 65536))
            if bits < 64:
                v &= (1 << bits) - 1
            if v < n:
                return v

    def permutation(self, n: int) -> NDArray[np.intp]:
        """``sample.int(n)`` minus one."""
        pool = list(range(n))
        out = np.empty(n, dtype=np.intp)
        remaining = n
        for i in range(n):
            j = self.index(remaining)
            out[i] = pool[j]
            remaining -= 1
            pool[j] = pool[remaining]
        return out


def r_foldid(n: int, nfolds: int = 10, seed: int = 0) -> NDArray[np.intp]:
    """Fold assignment of Step 2 for the seed ``seed`` of the analysis.

    Reproduces ``set.seed(seed + 800000); sample(rep(seq_len(nfolds),
    length.out = n))``.
    """
    nfolds = int(max(2, min(int(nfolds), n)))
    labels = np.resize(np.arange(1, nfolds + 1), n)
    return labels[RUniformStream(int(seed) + 800000).permutation(n)]


def r_integration_uniforms(seed: int = 1) -> Callable[[int], Callable[[int], FloatArray]]:
    """Uniform numbers of the Monte Carlo draws of Step 2.

    The draws are generated in chunks, and chunk ``c`` (numbered from 1) uses
    the stream of ``set.seed(seed + c)``.  The returned function takes the
    chunk number and returns the stream of that chunk.
    """

    def stream(chunk: int) -> Callable[[int], FloatArray]:
        return RUniformStream(int(seed) + int(chunk)).uniform

    return stream
