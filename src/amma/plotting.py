"""Convergence curves of the alternating estimator of Step 1."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._table import Table
from .step1 import Step1Fit


def plot_convergence(
    result: Any, title: str = "Step 1, alternating estimator", axes: Any = None
) -> Table:
    """Draw the convergence curves of the alternating estimator.

    Left panel: the change of the offsets in each round, the largest absolute
    change (filled points, the quantity of the stopping rule) and the root mean
    squared change (open points), on a logarithmic axis with the tolerance of
    the stopping rule as a horizontal line.  Right panel: the penalized negative
    log-likelihood of the taxon fits, summed over the fitted taxa, at the
    offsets each round starts from.  The update of the offsets is a
    least-squares step and not a likelihood step, so the likelihood levels off
    at the fixed point and is not required to decrease in every round.

    Parameters
    ----------
    result : AmmaResult or Step1Fit
        A result of :func:`amma.fit` or a Step-1 fit.
    title : str
        Title of the figure.
    axes : sequence of two matplotlib axes, optional
        Axes to draw on; a new figure is created when omitted.

    Returns
    -------
    Table
        The curves: ``iteration``, ``max_offset_change``, ``residual_rmse`` and
        ``penalized_nll``.

    Raises
    ------
    ValueError
        When the fit carries no record of the rounds (supplied offsets).
    ImportError
        When matplotlib is not installed (``pip install amma[plot]``).
    """
    step1: Step1Fit = result.step1 if hasattr(result, "step1") else result
    diag = step1.iteration_diagnostics
    if diag.nrow == 0 or "penalized_nll" not in diag:
        raise ValueError(
            "The fit carries no record of the rounds of Step 1 (the offsets were supplied)."
        )
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised without matplotlib only
        raise ImportError(
            "plot_convergence requires matplotlib; install it with `pip install amma[plot]`."
        ) from exc

    iteration = np.asarray(diag["iteration"], dtype=float)
    eps = float(np.finfo(np.float64).eps)
    largest = np.maximum(np.asarray(diag["max_offset_change"], dtype=float), eps)
    rms = np.maximum(np.asarray(diag["residual_rmse"], dtype=float), eps)
    conv = step1.convergence or {}
    tol = conv.get("tolerance", float("nan"))
    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    else:
        fig = axes[0].figure
    left, right = axes[0], axes[1]
    left.plot(iteration, largest, "-o", color="black", label="largest absolute change")
    left.plot(
        iteration,
        rms,
        ":o",
        color="black",
        markerfacecolor="none",
        label="root mean squared change",
    )
    if tol is not None and np.isfinite(tol):
        left.axhline(tol, linestyle="--", color="black", label="tolerance")
    left.set_yscale("log")
    left.set_xlabel("Round")
    left.set_ylabel("Change of the offsets in one round")
    left.set_title("Change of the offsets")
    left.legend(frameon=False)
    right.plot(iteration, np.asarray(diag["penalized_nll"], dtype=float), "-o", color="black")
    right.set_xlabel("Round")
    right.set_ylabel("Penalized negative log-likelihood")
    right.set_title("Likelihood of the taxon fits")
    for ax in (left, right):
        ax.set_xticks(iteration)
    converged = conv.get("converged")
    rounds = diag.nrow
    if converged is None:
        status = f"{rounds} rounds (fixed number)"
    elif converged:
        status = f"tolerance {tol:.3g} reached after {rounds} rounds"
    else:
        status = f"tolerance {tol:.3g} not reached in {rounds} rounds"
    fig.suptitle(f"{title}: {status}")
    return Table(
        {
            name: np.asarray(diag[name])
            for name in ("iteration", "max_offset_change", "residual_rmse", "penalized_nll")
        }
    )
