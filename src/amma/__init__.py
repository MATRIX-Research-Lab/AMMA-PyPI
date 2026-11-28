"""AMMA: mediation analysis of microbiome abundance and prevalence.

The package implements the AMMA procedure for an exposure, the taxa of a
microbiome count table as high-dimensional mediators with an abundance part
and a presence part, and a continuous, binary, ordinal or count outcome.
Step 1 fits a censored two-part model to every taxon with sample-specific
offsets and tests the exposure coefficient of each part; Step 2 reconstructs
the two parts and tests their outcome coefficients by a de-sparsified lasso;
Step 3 retains the pairs with an exposure-side P value at most the level and
applies the Benjamini-Hochberg procedure to the outcome-side P values of the
retained pairs.  Natural direct and indirect effects are estimated as a
secondary analysis.

Functions
---------
fit
    The procedure; returns an :class:`AmmaResult`.
effects
    Direct and indirect effect estimates; returns an :class:`EffectsResult`.
plot_convergence
    Convergence curves of the alternating estimator of Step 1.
"""

from __future__ import annotations

from ._table import Table
from .effects import EffectsResult, effects
from .plotting import plot_convergence
from .procedure import AmmaResult, fit

__version__ = "0.1.0"

__all__ = [
    "AmmaResult",
    "EffectsResult",
    "Table",
    "__version__",
    "effects",
    "fit",
    "plot_convergence",
]
