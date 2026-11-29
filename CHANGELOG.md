# Changelog

## Unreleased

- Clarify that the Step-3 adjustment is outcome-side only and does not
  generally control false discovery rate over the full mediation null.
- Reject constant Boolean binary outcomes, non-integer convergence limits,
  and offset labels that do not match labeled samples.
- Handle duplicate pandas covariate labels and validate row counts before
  encoding categorical covariates.
- Skip identical starting points when fitting the screening null mixture.

## 0.1.0

Initial version: the Python implementation of AMMA, mediation analysis of
microbiome abundance and prevalence, tested for numerical agreement with the
R package AMMA (version 0.99.0).

- `amma.fit`: Step 1 (censored two-part taxon model with sample-specific
  offsets estimated by the alternating estimator, exposure-side tests of the
  abundance and presence parts, adaptive tested family), Step 2
  (reconstruction of the two parts and de-sparsified lasso for continuous,
  binary, ordinal and count outcomes) and Step 3 (retention on the exposure
  side and the Benjamini-Hochberg procedure on the outcome side).
- Options: supplied offsets with the latent-presence statistic, the
  adjustment set by post-double selection (continuous outcome), the
  iteration of Step 1 to convergence with its convergence record, and the
  Box-Cox scale of the abundance part (`boxcox_lambda`), a heuristic
  sensitivity analysis of the log scale.
- `AmmaResult`: tested pairs, reported pairs, taxon table, sample offsets,
  convergence record and summary.
- `amma.effects`: natural direct and indirect effects with standard errors and
  Wald intervals.
- `amma.plot_convergence`: convergence curves of Step 1 (requires
  matplotlib).
