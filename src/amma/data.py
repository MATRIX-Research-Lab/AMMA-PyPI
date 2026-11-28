"""The data object of the procedure."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

#: Response types of the procedure.
RESPONSE_TYPES = ("continuous", "binary", "ordinal", "count")
_ALIASES = {"gaussian": "continuous"}
#: Names that a covariate cannot take: the names of the exposure, the response
#: and the intercept, and the names ``m1``, ``m2``, ... of the tested columns
#: of the response model.
_RESERVED_COVARIATE_NAMES = ("z", "y", "(Intercept)")
_TESTED_COLUMN_NAME = re.compile(r"m[0-9]+")


def normalize_response_type(response_type: str) -> str:
    """Return the canonical name of a response type.

    ``"gaussian"``, the name used by the R package AMMA, is
    accepted as a synonym of ``"continuous"``.
    """
    if not isinstance(response_type, str):
        raise ValueError("`response_type` must be a string.")
    name = _ALIASES.get(response_type, response_type)
    if name not in RESPONSE_TYPES:
        allowed = ", ".join(f'"{r}"' for r in RESPONSE_TYPES)
        raise ValueError(f"`response_type` must be one of {allowed}.")
    return name


@dataclass(frozen=True)
class AmmaData:
    """Observed data of one analysis.

    Attributes
    ----------
    counts : ndarray, shape (n, d)
        Taxon counts, samples in rows and taxa in columns.
    exposure : ndarray, shape (n,)
        Exposure.
    covariates : ndarray, shape (n, p)
        Covariates (``p`` may be zero).
    response : ndarray, shape (n,)
        Response.
    response_type : str
        One of ``"continuous"``, ``"binary"``, ``"ordinal"``, ``"count"``.
    taxon_names, sample_names, covariate_names : tuple of str
        Labels of the taxa, samples and covariates.
    """

    counts: FloatArray
    exposure: FloatArray
    covariates: FloatArray
    response: FloatArray
    response_type: str
    taxon_names: tuple[str, ...]
    sample_names: tuple[str, ...]
    covariate_names: tuple[str, ...]

    @property
    def n(self) -> int:
        """Number of samples."""
        return int(self.counts.shape[0])

    @property
    def d(self) -> int:
        """Number of taxa."""
        return int(self.counts.shape[1])

    def step1_design(self) -> FloatArray:
        """Design matrix of Step 1: intercept, exposure, covariates."""
        return np.column_stack([np.ones(self.n), self.exposure, self.covariates])

    def step2_design(self) -> FloatArray:
        """Unpenalized block of the Step-2 design: exposure, covariates."""
        return np.column_stack([self.exposure, self.covariates])


def as_data(
    counts: ArrayLike,
    exposure: ArrayLike,
    response: ArrayLike,
    response_type: str | None = None,
    covariates: ArrayLike | None = None,
    taxon_names: Sequence[str] | None = None,
    sample_names: Sequence[str] | None = None,
    covariate_names: Sequence[str] | None = None,
) -> AmmaData:
    """Validate the inputs and build the data object.

    Parameters
    ----------
    counts : array_like, shape (n, d)
        Finite, nonnegative taxon counts.
    exposure : array_like, shape (n,)
        One finite exposure value per sample.
    response : array_like, shape (n,)
        One finite response value per sample.
    response_type : str, optional
        Response type.  When omitted, a response with exactly the two values 0
        and 1 is binary and any other response is continuous.
    covariates : array_like, shape (n, p), optional
        Finite covariates; omitted for an analysis without covariates.
    taxon_names, sample_names, covariate_names : sequence of str, optional
        Labels; defaults are ``taxon_1``, ``sample_1``, ``x1`` and so on.
        The sample names must be unique.  The covariate names must be unique
        and must differ from ``z``, ``y``, ``(Intercept)`` and ``m1``,
        ``m2``, ..., the names of the exposure, the response, the intercept
        and the tested columns in the response model.

    Returns
    -------
    AmmaData

    Raises
    ------
    ValueError
        When an input does not satisfy the conditions above.
    """
    o = np.asarray(counts, dtype=np.float64)
    if o.ndim != 2 or not np.all(np.isfinite(o)) or np.any(o < 0):
        raise ValueError("counts must be a finite, nonnegative numeric matrix.")
    n, d = o.shape
    z = np.asarray(exposure, dtype=np.float64).reshape(-1)
    if z.size != n or not np.all(np.isfinite(z)):
        raise ValueError("exposure must contain one finite value per row of counts.")
    if covariates is None:
        x = np.zeros((n, 0), dtype=np.float64)
    else:
        x = np.asarray(covariates, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
    if x.ndim != 2 or x.shape[0] != n or not np.all(np.isfinite(x)):
        raise ValueError("covariates must be a finite matrix with one row per sample.")
    y = np.asarray(response, dtype=np.float64).reshape(-1)
    if y.size != n or not np.all(np.isfinite(y)):
        raise ValueError("response must contain one finite value per sample.")
    if response_type is None:
        values = np.unique(y)
        is_binary = values.size == 2 and bool(np.all(np.isin(values, (0.0, 1.0))))
        response_type = "binary" if is_binary else "continuous"
    response_type = normalize_response_type(response_type)
    taxa = (
        tuple(f"taxon_{j + 1}" for j in range(d))
        if taxon_names is None
        else tuple(str(t) for t in taxon_names)
    )
    samples = (
        tuple(f"sample_{i + 1}" for i in range(n))
        if sample_names is None
        else tuple(str(s) for s in sample_names)
    )
    covs = (
        tuple(f"x{k + 1}" for k in range(x.shape[1]))
        if covariate_names is None
        else tuple(str(c) for c in covariate_names)
    )
    if len(taxa) != d or len(samples) != n or len(covs) != x.shape[1]:
        raise ValueError("the labels do not match the dimensions of the data.")
    if len(set(samples)) != n:
        raise ValueError("The sample names must be unique.")
    reserved = [
        c for c in covs if c in _RESERVED_COVARIATE_NAMES or _TESTED_COLUMN_NAME.fullmatch(c)
    ]
    if len(set(covs)) != len(covs) or reserved:
        raise ValueError(
            "The covariate names must be unique and must differ from `z`, `y`, "
            "`(Intercept)` and the names m1, m2, and so on."
        )
    return AmmaData(o, z, x, y, response_type, taxa, samples, covs)
