"""The AMMA procedure: Step 1, the tested family, Step 2 and Step 3."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import rcompat
from ._table import Table, format_table
from .data import AmmaData, as_data, normalize_response_type
from .direct import DirectEffect, direct_effect
from .screening import Screening, normalize_k, screen
from .step1 import Step1Fit, check_boxcox_lambda, fit_step1
from .step2 import Bundle, Step2Fit, build_bundle, debiased_lasso
from .step2_pds import AdjustmentSet, pds_adjustment
from .step3 import Step3Result, decide

FloatArray = NDArray[np.float64]
UniformSource = Callable[[int], Callable[[int], FloatArray]]

_FAMILY = {
    "continuous": "gaussian",
    "binary": "binomial",
    "ordinal": "ordinal",
    "count": "quasipoisson",
}


@dataclass
class AmmaResult:
    """Result of :func:`amma.fit`.

    The results are read with the methods :meth:`tested_pairs`,
    :meth:`reported_pairs`, :meth:`taxon_table`, :meth:`sample_offsets`,
    :meth:`convergence_record` and :meth:`summary`; :func:`amma.effects`
    computes effect estimates from the result and :func:`amma.plot_convergence`
    draws the convergence curves of Step 1.  The other attributes hold the
    complete fit of the three steps.

    Attributes
    ----------
    outcome_type : str
        ``"continuous"``, ``"binary"``, ``"ordinal"`` or ``"count"``.
    alpha : float
        Level of Step 3.
    settings : dict
        The arguments of the analysis.
    data : AmmaData
        The data of the analysis.
    table : Table
        One row per tested pair, with the internal column names.
    step1 : Step1Fit
        The Step-1 fit.
    screening : Screening
        Exposure-side statistics, null scales and tested family.
    step2 : Step2Fit
        The de-sparsified lasso fit.
    step3 : Step3Result
        The decisions of Step 3.
    direct : DirectEffect
        The exposure coefficient of the outcome model.
    adjustment : AdjustmentSet or None
        The adjustment set (``adjustment="pds"``).
    boxcox_lambda : float
        The Box-Cox parameter of the abundance part (0 is the log scale).
    """

    table: Table
    step1: Step1Fit
    step2: Step2Fit
    step3: Step3Result
    screening: Screening
    family: dict[str, NDArray[np.intp]]
    k: dict[str, int]
    k_rule: dict[str, Any] | None
    foldid: NDArray[np.intp]
    outcome_type: str
    alpha: float
    null_scale: str
    prevalence_statistic: str
    offset_source: str
    count_anchor: str | None
    ordinal_variance: str | None
    variance_method: str
    anchor_rule: str
    seed: int
    data: AmmaData
    bundle: Bundle
    direct: DirectEffect
    adjustment: AdjustmentSet | None = None
    settings: dict[str, Any] = field(default_factory=dict)
    boxcox_lambda: float = 0.0

    @property
    def reported(self) -> Table:
        """Rows of the internal table that are reported."""
        return self.table.subset(np.asarray(self.table["reported"], dtype=bool))

    def tested_pairs(self) -> Table:
        """The tested (taxon, part) pairs.

        Returns
        -------
        Table
            One row per tested pair: ``taxon``, ``index`` (one-based taxon
            index), ``part``, the exposure-side quantities
            ``exposure_p_marginal``, ``exposure_scale``, ``exposure_cutoff``
            and ``exposure_p`` (the P value conditional on the selection into
            the tested family), the outcome-side ``estimate``, ``se`` and
            ``statistic`` of the de-sparsified coefficient (per standard
            deviation of the reconstructed column), ``outcome_p``,
            ``converged``, ``retained`` (exposure-side P value at most
            ``alpha``), ``outcome_q`` (the Benjamini-Hochberg adjusted
            outcome-side P value among the retained pairs, missing for a pair
            that is not retained; not a joint mediation-adjusted P value) and
            ``reported``. With
            ``adjustment="pds"`` the column ``identification`` gives the
            status of every tested coefficient.
        """
        tab = self.table
        retained = np.asarray(tab["retained"], dtype=bool)
        q = np.where(retained, np.asarray(tab["q_value"], dtype=float), np.nan)
        cols: dict[str, Any] = {
            "taxon": tab["taxon"],
            "index": np.asarray(tab["j"], dtype=int),
            "part": tab["part"],
            "exposure_p_marginal": tab["exposure_p_marginal"],
            "exposure_scale": tab["exposure_scale"],
            "exposure_cutoff": tab["exposure_cutoff"],
            "exposure_p": tab["exposure_p"],
            "estimate": tab["estimate"],
            "se": tab["se"],
            "statistic": tab["statistic"],
            "outcome_p": tab["p"],
            "converged": tab["converged"],
            "retained": retained,
            "outcome_q": q,
            "reported": np.asarray(tab["reported"], dtype=bool),
        }
        if "identification" in tab:
            cols["identification"] = tab["identification"]
        return Table(cols)

    def reported_pairs(self) -> Table:
        """The reported pairs, the rows of :meth:`tested_pairs` ordered by ``outcome_p``."""
        tab = self.tested_pairs()
        rep = tab.subset(tab["reported"])
        order = np.argsort(np.asarray(rep["outcome_p"], dtype=float), kind="stable")
        return rep.subset(order)

    def taxon_table(self) -> Table:
        """The Step-1 results of every taxon.

        Returns
        -------
        Table
            ``taxon``, ``index``, ``detections`` (number of samples in which
            the taxon is detected), ``fitted`` (whether the two-part model was
            fitted), ``abundance_estimate``, ``abundance_estimable`` (whether
            the abundance exposure coefficient is estimable), ``abundance_p``,
            ``prevalence_estimate`` and ``prevalence_p``.  The presence
            quantities are those of the statistic in use: the logistic
            regression of the detection indicator, or, with
            ``prevalence_statistic="latent"``, the latent-presence coefficient
            of the two-part model and its likelihood-ratio P value (the Wald P
            value when the former is not available).
        """
        tab = self.step1.table
        latent = self.prevalence_statistic == "latent"
        if latent:
            lrt = np.asarray(tab["p_delta1_lrt"], dtype=float)
            prev_p = np.where(np.isfinite(lrt), lrt, np.asarray(tab["p_delta1_wald"], float))
            prev_est = tab["delta1_hat"]
        else:
            prev_p = tab["p_prev_obs"]
            prev_est = tab["delta1_obs_hat"]
        return Table(
            {
                "taxon": tab["taxon"],
                "index": np.asarray(tab["j"], dtype=int),
                "detections": np.asarray(tab["n_pos"], dtype=int),
                "fitted": np.asarray(tab["ok"], dtype=bool),
                "abundance_estimate": tab["a1_hat"],
                "abundance_estimable": np.asarray(tab["a1_estimable"], dtype=bool),
                "abundance_p": tab["p_a1"],
                "prevalence_estimate": prev_est,
                "prevalence_p": prev_p,
            }
        )

    def sample_offsets(self) -> FloatArray:
        """The sample-specific offsets of Step 1 (centered), one per sample."""
        return np.asarray(self.step1.offsets, dtype=np.float64).copy()

    def convergence_record(self) -> dict[str, Any]:
        """The record of the rounds of the alternating estimator of Step 1.

        Returns
        -------
        dict
            ``rounds`` (a Table with ``iteration``, ``max_offset_change``,
            ``residual_rmse``, ``penalized_nll`` and ``n_fitted_taxa``),
            ``rule`` (``"fixed"``, ``"convergence"`` or ``"supplied"``),
            ``iterations``, ``tolerance``, ``converged`` and ``last_change``.
        """
        diag = self.step1.iteration_diagnostics
        keep = ("iteration", "max_offset_change", "residual_rmse", "penalized_nll", "n_fitted_taxa")
        rounds = Table({name: diag[name] for name in keep if name in diag})
        conv = self.step1.convergence
        if self.step1.offset_source == "supplied":
            return {
                "rounds": rounds,
                "rule": "supplied",
                "iterations": 0,
                "tolerance": math.nan,
                "converged": None,
                "last_change": math.nan,
            }
        return {
            "rounds": rounds,
            "rule": conv.get("rule"),
            "iterations": conv.get("iterations"),
            "tolerance": conv.get("tolerance"),
            "converged": conv.get("converged"),
            "last_change": conv.get("last_change"),
        }

    def summary(self) -> Table:
        """Counts per part: tested, null scale, retained, reported and not converged pairs."""
        tab = self.tested_pairs()
        parts = ("abundance", "prevalence")
        scale = self.screening.reference.scale
        rows: dict[str, list[Any]] = {
            "part": list(parts),
            "tested": [],
            "null_scale": [],
            "retained": [],
            "reported": [],
            "not_converged": [],
        }
        for part in parts:
            sel = tab["part"] == part
            rows["tested"].append(int(np.sum(sel)))
            rows["null_scale"].append(float(scale[part]))
            rows["retained"].append(int(np.sum(tab["retained"][sel])))
            rows["reported"].append(int(np.sum(tab["reported"][sel])))
            rows["not_converged"].append(int(np.sum(~np.asarray(tab["converged"][sel], bool))))
        return Table(rows)

    def __repr__(self) -> str:
        lines = [
            f"AmmaResult: {self.outcome_type} outcome, {self.data.n} samples, {self.data.d} taxa"
        ]
        record = self.convergence_record()
        if record["rule"] == "supplied":
            offsets = "supplied offsets"
        elif record["rule"] == "fixed":
            offsets = f"estimated, {record['iterations']} rounds"
        elif record["rule"] != "convergence":
            offsets = "estimated"
        else:
            met = "tolerance met" if record["converged"] else "tolerance not met"
            offsets = f"estimated, {record['iterations']} rounds, {met}"
        lines.append(f"Offsets: {offsets}")
        if self.prevalence_statistic == "latent":
            lines.append("Presence statistic: latent presence")
        if self.adjustment is not None:
            lines.append("Adjustment set: post-double selection")
        if self.boxcox_lambda != 0:
            lines.append(f"Abundance part: Box-Cox scale, lambda = {self.boxcox_lambda:g}")
        tab = self.tested_pairs()
        lines.append(
            f"Tested pairs: {int(np.sum(tab['part'] == 'abundance'))} abundance, "
            f"{int(np.sum(tab['part'] == 'prevalence'))} prevalence"
        )
        ok = np.asarray(self.step1.table["ok"], dtype=bool)
        not_estimable = int(np.sum(ok & ~np.asarray(self.step1.table["a1_estimable"], bool)))
        if not_estimable:
            lines.append(
                f"Taxa without an estimable abundance exposure coefficient: {not_estimable}"
            )
        lines.append(
            f"Level {self.alpha:g}: {int(np.sum(tab['retained']))} retained, "
            f"{int(np.sum(tab['reported']))} reported"
        )
        rep = self.reported_pairs()
        if rep.nrow:
            lines.append("Reported pairs:")
            cols = ("taxon", "part", "estimate", "exposure_p", "outcome_p", "outcome_q")
            lines.append(format_table(Table({c: rep[c] for c in cols})))
        return "\n".join(lines)


def _choice(value: str, allowed: Sequence[str], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        options = ", ".join(f'"{a}"' for a in allowed)
        raise ValueError(f"`{name}` must be one of {options}.")
    return value


def _check_ordinal_coding(response: FloatArray) -> None:
    """Require an ordinal outcome coded 1, ..., K with every category observed."""
    categories = np.unique(response)
    codes = np.arange(1, categories.size + 1, dtype=np.float64)
    if not np.array_equal(categories, codes):
        raise ValueError(
            "For the ordinal outcome, the outcome must be coded 1, ..., K with every "
            "category observed."
        )


def _check_step1(
    step1: Step1Fit,
    data: AmmaData,
    source: str,
    prevalence_statistic: str,
    boxcox_lambda: float = 0.0,
) -> None:
    if not isinstance(step1, Step1Fit) or step1.n != data.n or step1.d != data.d:
        raise ValueError("`step1` is not a Step-1 fit of data with these dimensions.")
    if step1.table.nrow != data.d:
        raise ValueError("`step1` is not a Step-1 fit of data with these dimensions.")
    if step1.offset_source != source:
        raise ValueError(
            f"`step1` was fitted with {step1.offset_source} offsets, and the call requests "
            f"{source} offsets."
        )
    has_latent = bool(np.any(np.isfinite(step1.table["p_delta1_lrt"])))
    if has_latent != (prevalence_statistic == "latent"):
        raise ValueError(
            f'`step1` was not fitted with prevalence_statistic = "{prevalence_statistic}".'
        )
    fitted = float(getattr(step1, "boxcox_lambda", 0.0) or 0.0)
    if fitted != boxcox_lambda:
        raise ValueError(
            f"`step1` was fitted with boxcox_lambda = {fitted:g}, not {boxcox_lambda:g}."
        )


def _fit(
    counts: ArrayLike,
    exposure: ArrayLike,
    response: ArrayLike,
    response_type: str,
    covariates: ArrayLike | None = None,
    *,
    seed: int,
    k: int | str | Mapping[str, int] = "adaptive",
    nfolds: int = 10,
    alpha: float = 0.10,
    null_scale: str = "mixture",
    offsets: ArrayLike | None = None,
    k_level: float = 0.5,
    k_min: int = 8,
    k_max: int = 64,
    count_anchor: str = "exact",
    ordinal_variance: str = "df",
    prevalence_statistic: str = "detection",
    step1: Step1Fit | None = None,
    adjustment: str = "none",
    pds_penalty: str = "formula",
    pds_max: int = 32,
    step1_rounds: int | str = 2,
    step1_tol: float = 1e-3,
    step1_max_rounds: int = 50,
    foldid: ArrayLike | None = None,
    integration_uniforms: UniformSource | None = None,
    convergence_plot: bool = False,
    boxcox_lambda: float = 0.0,
    taxon_names: Sequence[str] | None = None,
    sample_names: Sequence[str] | None = None,
    covariate_names: Sequence[str] | None = None,
) -> AmmaResult:
    """The procedure with every setting of the method (internal).

    The public entry point :func:`fit` calls this function with the default
    settings.  The further arguments are the size of the tested family
    (``k``, ``k_level``, ``k_min``, ``k_max``), the number of folds, the null
    scale, the anchor of the count outcome, the variance of the ordinal
    outcome, the cap of the adjustment set, a Step-1 fit to reuse, and the
    random inputs of Step 2 (``foldid``, ``integration_uniforms``).  When the
    inputs are omitted, the folds come from ``seed`` and posterior draws
    use the fixed integration seed of 1 (:mod:`amma.rcompat`).
    """
    response_type = normalize_response_type(response_type)
    data = as_data(
        counts,
        exposure,
        response,
        response_type,
        covariates=covariates,
        taxon_names=taxon_names,
        sample_names=sample_names,
        covariate_names=covariate_names,
    )
    family = _FAMILY[response_type]
    if response_type == "ordinal":
        _check_ordinal_coding(data.response)
    _choice(null_scale, ("mixture", "mad"), "null_scale")
    _choice(count_anchor, ("exact", "plugin"), "count_anchor")
    _choice(ordinal_variance, ("df", "empirical"), "ordinal_variance")
    _choice(prevalence_statistic, ("detection", "latent"), "prevalence_statistic")
    _choice(adjustment, ("none", "pds"), "adjustment")
    _choice(pds_penalty, ("formula", "cv_min"), "pds_penalty")
    if adjustment != "none" and response_type != "continuous":
        raise ValueError(
            'adjustment = "pds" is available for a continuous outcome '
            '(outcome_type = "continuous") only.'
        )
    k = normalize_k(k)
    boxcox_lambda = check_boxcox_lambda(boxcox_lambda)
    source = "amma" if offsets is None else "supplied"

    if step1 is None:
        step1 = fit_step1(
            data,
            shift_correction_applied=null_scale == "mixture",
            offsets=None if offsets is None else np.asarray(offsets, dtype=np.float64),
            rounds=step1_rounds,
            tol=step1_tol,
            max_rounds=step1_max_rounds,
            latent_presence_test=prevalence_statistic == "latent",
            boxcox_lambda=boxcox_lambda,
        )
        if convergence_plot and step1.convergence.get("rule") == "convergence":
            from .plotting import plot_convergence

            plot_convergence(step1)
    else:
        _check_step1(step1, data, source, prevalence_statistic, boxcox_lambda)

    if foldid is None:
        folds = rcompat.r_foldid(data.n, nfolds, int(seed))
    else:
        folds = np.asarray(foldid, dtype=np.intp).reshape(-1)
        if folds.size != data.n:
            raise ValueError("`foldid` must hold one fold per sample.")
    if integration_uniforms is None:
        integration_uniforms = rcompat.r_integration_uniforms(1)

    screening = screen(
        step1,
        k=k,
        null_scale=null_scale,
        prevalence_statistic=prevalence_statistic,
        k_level=k_level,
        k_min=k_min,
        k_max=k_max,
    )
    bundle = build_bundle(data, step1, screening.taxa, screening.parts)
    tested: NDArray[np.bool_] | None = None
    adjustment_set: AdjustmentSet | None = None
    status: np.ndarray | None = None
    if adjustment == "pds":
        adjustment_set = pds_adjustment(
            data, step1, screening.family, penalty=pds_penalty, kmax=pds_max, foldid=folds
        )
        bundle = adjustment_set.bundle
        tested = adjustment_set.tested
        status = adjustment_set.status

    variance_method = "cf_full" if response_type == "count" else "in_sample"
    anchor_rule = "lambda.min" if response_type == "count" else "lambda.1se"
    step2 = debiased_lasso(
        bundle,
        family,
        folds,
        anchor_rule=anchor_rule,
        variance_method=variance_method,
        count_anchor=count_anchor,
        ordinal_variance=ordinal_variance,
        integration_uniforms=integration_uniforms,
        tested=tested,
    )
    rows = slice(None) if tested is None else np.flatnonzero(tested)
    p = step2.p[rows].copy()
    estimate = step2.estimate[rows].copy()
    se = step2.se[rows].copy()
    statistic = step2.statistic[rows].copy()
    stable = step2.stability["stable"][rows].astype(bool)
    converged = np.isfinite(p) & stable
    columns: dict[str, Any] = {
        "taxon": np.array([data.taxon_names[j - 1] for j in screening.taxa], dtype=object),
        "j": screening.taxa,
        "part": screening.parts,
    }
    if status is not None:
        bad = np.array([str(s).startswith("not_identified") for s in status], dtype=bool)
        p[bad] = 1.0
        estimate[bad] = np.nan
        se[bad] = np.nan
        statistic[bad] = np.nan
        converged[bad] = False
    columns.update(p=p, estimate=estimate, se=se, statistic=statistic, converged=converged)
    if status is not None:
        columns["identification"] = status
    columns.update(screening.exposure)
    columns["exposure_p"] = screening.exposure["exposure_p_conditional"]
    step3 = decide(columns["exposure_p"], p, converged, level=alpha)
    columns.update(retained=step3.retained, q_value=step3.q_value, reported=step3.reported)
    table = Table(columns)
    direct = direct_effect(step2, bundle, family, reported=np.flatnonzero(step3.reported) + 1)

    settings = {
        "outcome_type": response_type,
        "seed": int(seed),
        "alpha": float(alpha),
        "offsets": source,
        "prevalence_statistic": prevalence_statistic,
        "adjustment": adjustment,
        "pds_penalty": pds_penalty,
        "step1_rounds": step1_rounds,
        "step1_tol": step1_tol,
        "step1_max_rounds": step1_max_rounds,
        "boxcox_lambda": boxcox_lambda,
    }
    return AmmaResult(
        table=table,
        step1=step1,
        step2=step2,
        step3=step3,
        screening=screening,
        family=screening.family,
        k=screening.k,
        k_rule=screening.k_rule,
        foldid=folds,
        outcome_type=response_type,
        alpha=float(alpha),
        null_scale=null_scale,
        prevalence_statistic=prevalence_statistic,
        offset_source=step1.offset_source,
        count_anchor=count_anchor if response_type == "count" else None,
        ordinal_variance=ordinal_variance if response_type == "ordinal" else None,
        variance_method=variance_method,
        anchor_rule=anchor_rule,
        seed=int(seed),
        data=data,
        bundle=bundle,
        direct=direct,
        adjustment=adjustment_set,
        settings=settings,
        boxcox_lambda=boxcox_lambda,
    )


# ---------------------------------------------------------------------------
# Inputs of the public entry point
# ---------------------------------------------------------------------------

_OUTCOME_TYPES = ("continuous", "gaussian", "binary", "ordinal", "count")


def _names_of(obj: Any, axis: str) -> list[str] | None:
    labels = getattr(obj, axis, None)
    if labels is None or isinstance(obj, np.ndarray):
        return None
    try:
        values = [str(v) for v in list(labels)]
    except TypeError:
        return None
    return values


def _is_pandas_frame(obj: Any) -> bool:
    return hasattr(obj, "columns") and hasattr(obj, "dtypes") and hasattr(obj, "iloc")


def _check_counts(counts: Any, n: int) -> tuple[FloatArray, list[str] | None, list[str] | None]:
    samples = taxa = None
    if _is_pandas_frame(counts):
        samples = _names_of(counts, "index")
        taxa = _names_of(counts, "columns")
    try:
        x = np.asarray(counts, dtype=np.float64)
    except (TypeError, ValueError) as err:
        raise ValueError(
            "`counts` must be a numeric matrix of counts with samples in rows."
        ) from err
    if x.ndim != 2:
        raise ValueError("`counts` must be a numeric matrix of counts with samples in rows.")
    if x.shape[0] != n:
        if x.shape[1] == n:
            raise ValueError(
                "`counts` has one column per exposure value; samples must be in rows and taxa "
                "in columns (transpose the matrix)."
            )
        raise ValueError(f"`counts` must have one row per sample ({n} exposure values).")
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("`counts` must hold finite, nonnegative counts.")
    if x.shape[0] < 10 or x.shape[1] < 2:
        raise ValueError("`counts` must have at least 10 samples and 2 taxa.")
    return x, samples, taxa


def _levels(values: Any) -> tuple[list[Any], NDArray[np.intp]]:
    """Levels (in order) and zero-based codes of a categorical or text vector."""
    cat = getattr(values, "cat", None)
    if cat is not None:
        codes = np.asarray(cat.codes, dtype=np.intp)
        cats = list(cat.categories)
        if np.any(codes < 0):
            raise ValueError("missing values are not allowed")
        used = sorted(set(codes.tolist()))
        remap = {c: i for i, c in enumerate(used)}
        return [cats[c] for c in used], np.array([remap[c] for c in codes], dtype=np.intp)
    if hasattr(values, "categories") and hasattr(values, "codes"):
        codes = np.asarray(values.codes, dtype=np.intp)
        cats = list(values.categories)
        if np.any(codes < 0):
            raise ValueError("missing values are not allowed")
        used = sorted(set(codes.tolist()))
        remap = {c: i for i, c in enumerate(used)}
        return [cats[c] for c in used], np.array([remap[c] for c in codes], dtype=np.intp)
    arr = np.asarray(values, dtype=object).reshape(-1)
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in arr):
        raise ValueError("missing values are not allowed")
    levels = sorted(set(arr.tolist()))
    index = {v: i for i, v in enumerate(levels)}
    return levels, np.array([index[v] for v in arr], dtype=np.intp)


def _is_categorical(values: Any) -> bool:
    if hasattr(values, "cat") or (hasattr(values, "categories") and hasattr(values, "codes")):
        return True
    arr = np.asarray(values)
    return arr.dtype.kind in ("U", "S", "O")


def _is_logical(values: Any) -> bool:
    return np.asarray(values).dtype.kind == "b"


def _check_exposure(exposure: Any, n: int | None = None) -> FloatArray:
    if _is_categorical(exposure) and not _numeric_objects(exposure):
        try:
            levels, codes = _levels(exposure)
        except ValueError as err:
            raise ValueError("`exposure` must hold one finite value per sample.") from err
        if len(levels) != 2:
            raise ValueError(
                "A categorical or text `exposure` must have exactly two levels; use a numeric "
                "exposure otherwise."
            )
        z = codes.astype(np.float64)
    elif _is_logical(exposure):
        z = np.asarray(exposure, dtype=np.float64).reshape(-1)
    else:
        try:
            z = np.asarray(exposure, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as err:
            raise ValueError("`exposure` must hold one finite value per sample.") from err
    if (n is not None and z.size != n) or not np.all(np.isfinite(z)):
        raise ValueError("`exposure` must hold one finite value per sample.")
    if np.unique(z).size < 2:
        raise ValueError("`exposure` must take at least two distinct values.")
    return z


def _numeric_objects(values: Any) -> bool:
    """True for an object array whose entries are all real numbers."""
    if hasattr(values, "cat"):
        return False
    arr = np.asarray(values)
    if arr.dtype.kind != "O":
        return False
    return all(
        isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) for v in arr.ravel()
    )


def make_names(names: Sequence[str]) -> list[str]:
    """Syntactically valid and unique names, as R's ``make.names(unique = TRUE)``."""
    reserved = {
        "if",
        "else",
        "repeat",
        "while",
        "function",
        "for",
        "next",
        "break",
        "TRUE",
        "FALSE",
        "NULL",
        "Inf",
        "NaN",
        "NA",
        "NA_integer_",
        "NA_real_",
        "NA_character_",
        "in",
    }
    out = []
    for name in names:
        s = str(name)
        valid_start = s != "" and (
            s[0].isalpha() or (s[0] == "." and (len(s) == 1 or not s[1].isdigit()))
        )
        if not valid_start:
            s = "X" + s
        s = "".join(c if (c.isalnum() or c in "._") else "." for c in s)
        if s in reserved:
            s = s + "."
        out.append(s)
    seen: dict[str, int] = {}
    used = set()
    result = []
    for s in out:
        if s not in used:
            used.add(s)
            seen.setdefault(s, 0)
            result.append(s)
            continue
        k = seen.get(s, 0)
        while True:
            k += 1
            candidate = f"{s}.{k}"
            if candidate not in used:
                break
        seen[s] = k
        used.add(candidate)
        result.append(candidate)
    return result


def _covariate_names(names: list[str]) -> list[str]:
    reserved = ["z", "y"] + [nm for nm in names if re.fullmatch(r"m[0-9]+", nm)]
    return make_names(reserved + names)[len(reserved) :]


def _check_covariates(covariates: Any, n: int) -> tuple[FloatArray | None, list[str] | None]:
    if covariates is None:
        return None, None
    shape_error = (
        "`covariates` must be None, or a numeric matrix or data frame with one row per "
        "sample and finite values."
    )
    names: list[str] | None = None
    if _is_pandas_frame(covariates):
        frame = covariates
        if frame.shape[1] == 0:
            return None, None
        if frame.shape[0] != n:
            raise ValueError(shape_error)
        if bool(frame.isna().to_numpy().any()):
            raise ValueError("`covariates` must not contain missing values.")
        columns: list[FloatArray] = []
        names = []
        for name, col in frame.items():
            label = str(name)
            if _is_logical(col):
                columns.append(np.asarray(col, dtype=np.float64))
                names.append(label + "TRUE")
            elif _is_categorical(col) and not _numeric_objects(col):
                levels, codes = _levels(col)
                for i, level in enumerate(levels[1:], start=1):
                    columns.append((codes == i).astype(np.float64))
                    names.append(label + str(level))
            else:
                columns.append(np.asarray(col, dtype=np.float64))
                names.append(label)
        x = np.column_stack(columns) if columns else np.zeros((n, 0))
    else:
        try:
            x = np.asarray(covariates, dtype=np.float64)
        except (TypeError, ValueError) as err:
            raise ValueError(shape_error) from err
        if x.ndim == 1:
            x = x.reshape(-1, 1)
            names = ["x1"]
    if x.ndim != 2 or x.shape[0] != n or not np.all(np.isfinite(x)):
        raise ValueError(shape_error)
    if x.shape[1] == 0:
        return None, None
    return x, names


def _check_outcome(outcome: Any, outcome_type: str, n: int) -> FloatArray:
    values = outcome
    if np.asarray(values).size != n:
        raise ValueError("`outcome` must hold one value per sample.")
    if hasattr(values, "isna") and bool(np.asarray(values.isna()).any()):
        raise ValueError("`outcome` must not contain missing values.")
    if outcome_type == "continuous":
        try:
            y = np.asarray(values, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as err:
            raise ValueError("A continuous outcome must be numeric and finite.") from err
        if _is_logical(values) or not np.all(np.isfinite(y)):
            raise ValueError("A continuous outcome must be numeric and finite.")
        if np.unique(y).size < 3:
            raise ValueError("A continuous outcome must take at least three distinct values.")
        return y
    if outcome_type == "binary":
        if _is_categorical(values) and not _numeric_objects(values):
            levels, codes = _levels(values)
            if len(levels) != 2:
                raise ValueError(
                    "A binary outcome given as categories must have exactly two levels."
                )
            return codes.astype(np.float64)
        y = np.asarray(values, dtype=np.float64).reshape(-1)
        if not np.all(np.isin(y, (0.0, 1.0))) or np.unique(y).size != 2:
            raise ValueError("A binary outcome must take the values 0 and 1, both observed.")
        return y
    if outcome_type == "ordinal":
        if hasattr(values, "cat") or (hasattr(values, "categories") and hasattr(values, "codes")):
            _, codes = _levels(values)
            y = codes.astype(np.float64) + 1.0
        else:
            arr = np.asarray(values)
            if arr.dtype.kind not in ("i", "u", "f") and not _numeric_objects(values):
                raise ValueError(
                    "An ordinal outcome must be a categorical vector with ordered categories "
                    "or a numeric vector."
                )
            arr = arr.astype(np.float64).reshape(-1)
            if not np.all(np.isfinite(arr)):
                raise ValueError("`outcome` must not contain missing values.")
            levels = np.unique(arr)
            if np.array_equal(levels, np.arange(1, levels.size + 1, dtype=np.float64)):
                y = arr
            else:
                y = (np.searchsorted(levels, arr) + 1).astype(np.float64)
        if np.unique(y).size < 3:
            raise ValueError(
                "An ordinal outcome must have at least three observed categories; use "
                'outcome_type = "binary" for two.'
            )
        return y
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(y)) or np.any(y < 0) or np.any(y != np.round(y)):
        raise ValueError("A count outcome must hold nonnegative integers.")
    return y


def _check_seed(seed: Any, name: str = "seed") -> int:
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, numbers.Real)
        or not math.isfinite(float(seed))
        or float(seed) != round(float(seed))
        or abs(float(seed)) > 2147483647 - 800000
    ):
        raise ValueError(f"`{name}` must be one integer.")
    return int(seed)


def _check_level(value: Any, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(float(value))
        or not 0 < float(value) < 1
    ):
        raise ValueError(f"`{name}` must be one number in (0, 1).")
    return float(value)


def _check_rounds(rounds: Any, tol: Any, max_rounds: Any) -> tuple[int | str, float, int]:
    if isinstance(rounds, str) and rounds == "convergence":
        if (
            isinstance(tol, (bool, np.bool_))
            or not isinstance(tol, numbers.Real)
            or not math.isfinite(float(tol))
            or float(tol) <= 0
        ):
            raise ValueError("`step1_tol` must be one positive number.")
        if (
            isinstance(max_rounds, (bool, np.bool_))
            or not isinstance(max_rounds, numbers.Real)
            or not math.isfinite(float(max_rounds))
            or float(max_rounds) < 1
            or float(max_rounds) != round(float(max_rounds))
            or float(max_rounds) > 2147483647
        ):
            raise ValueError("`step1_max_rounds` must be one positive integer.")
        return "convergence", float(tol), int(max_rounds)
    if (
        isinstance(rounds, (bool, np.bool_))
        or not isinstance(rounds, numbers.Real)
        or not math.isfinite(float(rounds))
        or float(rounds) < 1
        or float(rounds) != round(float(rounds))
        or float(rounds) > 2147483647
    ):
        raise ValueError('`step1_rounds` must be one positive integer or "convergence".')
    return int(rounds), float(tol), int(max_rounds)


def _check_offsets(offsets: Any, n: int, sample_names: Sequence[str] | None) -> FloatArray | None:
    if offsets is None:
        return None
    raw_index = getattr(offsets, "index", None)
    index = _names_of(offsets, "index")
    try:
        values = np.asarray(offsets, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"`offsets` must be None or a numeric vector with one finite value per sample ({n})."
        ) from err
    if values.size != n or not np.all(np.isfinite(values)):
        raise ValueError(
            f"`offsets` must be None or a numeric vector with one finite value per sample ({n})."
        )
    if index is not None and sample_names is not None:
        labels = [str(name) for name in sample_names]
        positional = (
            type(raw_index).__name__ == "RangeIndex"
            and raw_index.start == 0
            and raw_index.stop == n
            and raw_index.step == 1
            and raw_index.name is None
        )
        if len(set(index)) == n and set(index) == set(labels):
            position = {name: i for i, name in enumerate(index)}
            values = values[[position[name] for name in labels]]
        elif not positional:
            raise ValueError(
                "The index of `offsets` must uniquely match the sample names; "
                "use an array for offsets in sample order."
            )
    return values


def fit(
    counts: ArrayLike,
    exposure: ArrayLike,
    outcome: ArrayLike,
    outcome_type: str,
    covariates: ArrayLike | None = None,
    *,
    seed: int,
    alpha: float = 0.10,
    offsets: ArrayLike | None = None,
    prevalence_statistic: str = "detection",
    adjustment: str = "none",
    pds_penalty: str = "formula",
    step1_rounds: int | str = 2,
    step1_tol: float = 1e-3,
    step1_max_rounds: int = 50,
    convergence_plot: bool = False,
    boxcox_lambda: float = 0.0,
    taxon_names: Sequence[str] | None = None,
    sample_names: Sequence[str] | None = None,
    covariate_names: Sequence[str] | None = None,
) -> AmmaResult:
    """Mediation analysis of microbiome abundance and prevalence (AMMA).

    For every taxon of a count table, the procedure tests whether its
    abundance part or its presence part mediates the association between an
    exposure and an outcome, and reports (taxon, part) pairs that meet the
    Step-3 reporting rule.

    **Model.**  For taxon ``j`` in sample ``i`` the observed count is the
    product of a presence indicator ``R_ij`` and a latent abundance
    ``M_ij``, with ``logit P(R_ij = 1) = D_i' delta_j`` and ``log M_ij |
    R_ij = 1 ~ N(D_i' alpha_j + s_i, sigma_j^2)``, where ``D_i`` holds an
    intercept, the exposure and the covariates and ``s_i`` is a
    sample-specific offset shared by every taxon of sample ``i``.  The latent
    abundance is observed only above the detection threshold, so a zero count
    is either an absent taxon or a present taxon below detection.

    **Step 1 (exposure side).**  The model is fitted taxon by taxon by
    penalized maximum likelihood; the offsets are estimated by alternating
    the taxon fits with a least-squares decomposition of the residuals of the
    detected counts into sample and taxon effects (two rounds), followed by a
    final fit at the estimated offsets.  The exposure-side statistic of a
    pair is the signed normal score of the P value of a likelihood-ratio test
    of the exposure coefficient.  In the abundance part, the statistic ``L``
    of a taxon detected in ``m`` samples, with ``q`` columns in ``D``, is
    referred to the F distribution through ``P = Pr{F(1, m - q) >= (m - q)
    (exp(L / m) - 1)}``; in the presence part, the test is the
    likelihood-ratio test of a logistic regression of the detection
    indicator.  Within each part the statistics are divided by an empirical
    null scale, and the tested family consists of the ``k`` pairs with the
    largest absolute statistics, where ``k`` is the number of pairs whose
    Benjamini-Hochberg adjusted marginal exposure-side P value is at most
    0.5, bounded to the interval from 8 to 64.  The exposure-side P value of
    a tested pair is conditional on its selection into the family.

    **Step 2 (outcome side).**  The two parts of every tested taxon are
    reconstructed from their conditional distribution given the observed
    counts.  A penalized outcome model is fitted to the reconstructed
    columns, the exposure and the covariates, with the penalty selected by
    tenfold cross-validation, and each tested coefficient is corrected by one
    Newton step along a node-wise decorrelated direction (de-sparsified
    lasso).  For a binary or an ordinal outcome the outcome probabilities are
    integrated over the conditional distribution of the reconstructed
    columns; for a count outcome the mean is the exact conditional moment of
    the log-linear model.

    **Step 3 (decision).**  The pairs whose exposure-side P value is at most
    ``alpha`` are retained, and the Benjamini-Hochberg procedure at level
    ``alpha`` is applied to the outcome-side P values of the retained pairs.
    The adjustment is outcome-side only; the rule does not generally control
    the false discovery rate over the full mediation null at ``alpha``.
    Treat reported pairs as candidates for follow-up.

    **Taxa detected in one exposure group.**  When the design restricted to
    the samples in which a taxon is detected does not have full column rank,
    or when ``m <= q`` (for example, for a taxon detected in one exposure
    group only), the abundance exposure coefficient is not estimable: the
    abundance part of the taxon has no statistic and is not tested (column
    ``abundance_estimable`` of :meth:`AmmaResult.taxon_table`), and its
    presence part is analyzed as that of any other taxon.  The abundance
    coefficients of such a taxon are determined mainly by the penalty of the
    Step-1 likelihood and only weakly by the data; when its presence part is
    tested, they are used in the reconstruction of its columns in Step 2, so
    its outcome-side results are numerically less stable than those of other
    taxa.

    Parameters
    ----------
    counts : array_like, shape (n, d)
        Nonnegative counts, samples in rows and taxa in columns (a NumPy
        array or a pandas DataFrame, whose index and columns give the sample
        and taxon names).  At least 10 samples and 2 taxa.
        Supply exposure, outcome and covariates in the row order of counts.
        Their pandas indexes are ignored. Taxon labels may repeat. The
        ``index`` column in results identifies each taxon by input position.
    exposure : array_like, shape (n,)
        The exposure: numeric, Boolean, or categorical with two levels (the
        second level in sorted or category order is coded 1).
    outcome : array_like, shape (n,)
        The outcome.  A continuous outcome is numeric with at least three
        distinct values; a binary outcome is numeric with the values 0 and 1,
        Boolean, or categorical with two levels (the second level is coded
        1); an ordinal outcome is a pandas Categorical (categories in their
        order) or a numeric vector whose sorted distinct values are the
        ordered categories, with at least three observed categories, and its
        observed categories are coded ``1, ..., K`` in increasing order
        before the analysis; a count outcome holds nonnegative integers.
    outcome_type : {"continuous", "binary", "ordinal", "count"}
        The type of the outcome (``"gaussian"`` is accepted for
        ``"continuous"``).
    covariates : array_like, shape (n, p), optional
        Covariates: a numeric matrix, or a pandas DataFrame in which a
        categorical, text or Boolean column is represented by indicator
        columns of its levels other than the first.  Covariate names are made
        syntactically valid and unique as R's ``make.names`` makes them, and
        the names ``z``, ``y`` and ``m`` followed by digits, which the
        outcome model gives other columns, are changed in the same way.
    seed : int
        Controls the cross-validation folds of Step 2. Posterior integration
        for binary and ordinal outcomes uses 2,000 draws in chunks of 250,
        with a separate fixed seed of 1 plus the chunk number (starting at 1).
    alpha : float
        Level of Step 3 (0.10).
    offsets : array_like, shape (n,), optional
        ``None`` (the default), in which case the offsets are estimated by
        the alternating estimator of Step 1, or one value per sample, used as
        the offsets after centering. With named samples, an explicitly
        indexed pandas Series must match the sample names and is aligned by
        name. Use an array for offsets in sample order. The estimated
        offsets assume that the sampling fraction does not depend on the
        exposure. For data in which it may, offsets estimated by a method
        that accounts for this dependence are supplied here, together with
        ``prevalence_statistic="latent"``.
    prevalence_statistic : {"detection", "latent"}
        The exposure-side statistic of the presence part: from the logistic
        regression of the detection indicator (the default), or from the
        latent-presence coefficient ``delta_j`` of the two-part model, whose
        censoring model includes the offsets, so that a change of detection
        that the offsets explain is not attributed to the presence of the
        taxon.  The latent-presence statistics are centered and scaled by a
        two-group normal mixture fitted to them.
    adjustment : {"none", "pds"}
        The adjustment set of the Step-2 outcome model besides the tested
        family.  With ``"pds"`` (continuous outcome only) the outcome model
        also includes the other part of every tested taxon whose other part
        is not tested and the candidate columns chosen by post-double
        selection, so that each tested coefficient is adjusted for these
        columns; the tested family, the exposure side and Step 3 are
        unchanged.
    pds_penalty : {"formula", "cv_min"}
        Penalty of the lasso fits of post-double selection: the plug-in
        penalty ``2 c sqrt(n) sigma Phi^{-1}(1 - gamma / (2p))`` with ``c =
        1.1`` and ``gamma = 0.1 / log(n)`` (the default), or the penalty that
        minimizes the cross-validated error.
    step1_rounds : int or "convergence"
        Number of rounds of the alternating estimator of the offsets (2), or
        ``"convergence"``: the rounds continue until the largest absolute
        change of an offset between two rounds is below ``step1_tol``, with
        at most ``step1_max_rounds`` rounds; a warning is given when the
        tolerance is not reached.  Not used with supplied offsets.
    step1_tol, step1_max_rounds : float, int
        Tolerance (0.001) and largest number of rounds (50) of
        ``step1_rounds="convergence"``.
    convergence_plot : bool
        With ``step1_rounds="convergence"``, whether the convergence curves
        are drawn after Step 1 (:func:`amma.plot_convergence`, requires
        matplotlib).
    boxcox_lambda : float
        The scale of the abundance part: one finite number, at least 0, the
        same for every taxon and chosen by the analyst; 0 (the default) is the
        log transformation.  With ``lambda > 0`` the offsets ``s_i`` are
        estimated on the log scale as with ``lambda = 0`` (or supplied), the
        sampling fraction is removed on the count scale, and the corrected
        counts are transformed: a detected count contributes ``h(O_ij
        exp(-s_i))`` with ``h(x) = (x^lambda - 1) / lambda``, and the detection
        limit of sample ``i`` is ``h(exp(-s_i))``.  The taxon models are
        refitted on that scale at the fixed offsets, and every later step (the
        reconstruction, the outcome models, the adjustment set and the effect
        estimates) uses the transformed scale.  The option is a heuristic
        sensitivity analysis: the theory of the method is stated for the log
        scale, and the option has not been evaluated by simulation.  The
        abundance coefficients and the abundance part of the mediator are on
        the transformed scale; the tests, the reported pairs and the effects
        on the scale of the outcome mean remain comparable across values.
    taxon_names, sample_names, covariate_names : sequence of str, optional
        Labels; they take precedence over the labels of pandas inputs.  The
        sample names must be unique.

    Returns
    -------
    AmmaResult
        Read with :meth:`AmmaResult.tested_pairs`,
        :meth:`AmmaResult.reported_pairs`, :meth:`AmmaResult.taxon_table`,
        :meth:`AmmaResult.sample_offsets` and
        :meth:`AmmaResult.convergence_record`.

    Raises
    ------
    ValueError
        When an input is not valid.
    """
    if not isinstance(outcome_type, str) or outcome_type not in _OUTCOME_TYPES:
        raise ValueError(
            '`outcome_type` must be one of "continuous", "binary", "ordinal" or "count".'
        )
    outcome_type = normalize_response_type(outcome_type)
    seed = _check_seed(seed)
    alpha = _check_level(alpha, "alpha")
    _choice(prevalence_statistic, ("detection", "latent"), "prevalence_statistic")
    _choice(adjustment, ("none", "pds"), "adjustment")
    _choice(pds_penalty, ("formula", "cv_min"), "pds_penalty")
    if adjustment == "pds" and outcome_type != "continuous":
        raise ValueError(
            'adjustment = "pds" is available for a continuous outcome '
            '(outcome_type = "continuous") only.'
        )
    rounds, tol, max_rounds = _check_rounds(step1_rounds, step1_tol, step1_max_rounds)
    boxcox_lambda = check_boxcox_lambda(boxcox_lambda)
    z = _check_exposure(exposure)
    n = z.size
    x, frame_samples, frame_taxa = _check_counts(counts, n)
    y = _check_outcome(outcome, outcome_type, n)
    covs, frame_covs = _check_covariates(covariates, n)
    samples = list(sample_names) if sample_names is not None else frame_samples
    if samples is not None and len(set(str(s) for s in samples)) != len(samples):
        raise ValueError(
            "The sample names (sample_names, or the index of a counts DataFrame) must be unique."
        )
    taxa = list(taxon_names) if taxon_names is not None else frame_taxa
    cov_names: list[str] | None = None
    if covs is not None:
        if covariate_names is not None:
            raw = [str(c) for c in covariate_names]
        elif frame_covs is not None:
            raw = frame_covs
        else:
            raw = [f"x{k + 1}" for k in range(covs.shape[1])]
        if len(raw) != covs.shape[1]:
            raise ValueError("`covariate_names` must hold one name per covariate column.")
        cov_names = _covariate_names(raw)
    off = _check_offsets(offsets, n, samples)
    return _fit(
        x,
        z,
        y,
        outcome_type,
        covs,
        seed=seed,
        alpha=alpha,
        offsets=off,
        prevalence_statistic=prevalence_statistic,
        adjustment=adjustment,
        pds_penalty=pds_penalty,
        step1_rounds=rounds,
        step1_tol=tol,
        step1_max_rounds=max_rounds,
        convergence_plot=bool(convergence_plot),
        boxcox_lambda=boxcox_lambda,
        taxon_names=taxa,
        sample_names=samples,
        covariate_names=cov_names,
    )
