"""Step 3: retention on the exposure side, then the Benjamini-Hochberg rule.

At one level ``q``, the tested pairs whose retention-conditional exposure-side
P value is at most ``q`` are retained, and the Benjamini-Hochberg rule at level
``q`` is applied to the response-side P values of the retained pairs.  The
exposure-side P value is a function of the counts, the exposure and the
covariates alone, so the retained set does not depend on the response.
This outcome-side adjustment is not a general FDR guarantee for the full
mediation null.

This module corresponds to ``amma_step3.R`` of the R package AMMA.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._rmath import p_adjust_bh

FloatArray = NDArray[np.float64]


@dataclass
class Step3Result:
    """Decisions of Step 3.

    Attributes
    ----------
    exposure_p, outcome_p : ndarray
        P values as the rule reads them: a value that is not finite, and the
        response-side value of a pair whose Step-2 coordinate is not converged,
        is read as one.
    retained : ndarray of bool
        Pairs retained on the exposure side.
    q_value : ndarray
        Benjamini-Hochberg adjusted response-side P value within the retained
        pairs, and one for a pair that is not retained. It is not a joint
        mediation-adjusted P value.
    reported : ndarray of bool
        Retained pairs whose adjusted value is at most the level.
    n_retained : int
        Number of retained pairs.
    level : float
        The level ``q``.
    """

    exposure_p: FloatArray
    outcome_p: FloatArray
    retained: NDArray[np.bool_]
    q_value: FloatArray
    reported: NDArray[np.bool_]
    n_retained: int
    level: float


def decide(
    exposure_p: ArrayLike,
    outcome_p: ArrayLike,
    converged: ArrayLike | None = None,
    level: float = 0.10,
) -> Step3Result:
    """Apply the two-stage rule at one level.

    Parameters
    ----------
    exposure_p : array_like
        Retention-conditional exposure-side P values of the tested pairs.
    outcome_p : array_like
        Response-side P values of the tested pairs.
    converged : array_like of bool, optional
        Whether the Step-2 coordinate of every pair is converged.
    level : float
        The level ``q`` of the retention step and of the Benjamini-Hochberg rule.

    Returns
    -------
    Step3Result
    """
    pe = np.array(exposure_p, dtype=np.float64, copy=True)
    po = np.array(outcome_p, dtype=np.float64, copy=True)
    pe[~np.isfinite(pe)] = 1.0
    po[~np.isfinite(po)] = 1.0
    if converged is not None:
        po[~np.asarray(converged, dtype=bool)] = 1.0
    pe = np.minimum(np.maximum(pe, 0.0), 1.0)
    po = np.minimum(np.maximum(po, 0.0), 1.0)
    retained = pe <= level
    q_value = np.ones(pe.size)
    if np.any(retained):
        q_value[retained] = p_adjust_bh(po[retained])
    reported = (q_value <= level) & retained
    return Step3Result(pe, po, retained, q_value, reported, int(np.sum(retained)), float(level))
