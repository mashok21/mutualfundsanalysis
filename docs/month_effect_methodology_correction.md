# Month-Effect Methodology Correction

## Status

Authoritative correction note. The earlier unsupported month-effect wording is
superseded and must not be cited as a current project conclusion.

## Historical method

The earlier report compared:

- total observation-level return variance
- variance of month means
- variance of scheme means
- variance of category means

and then described those ratios as if they were additive shares of total
variance explained by month, scheme, and category.

## Why that was invalid

That approach is not a valid additive variance decomposition for this
unbalanced scheme-month panel because:

1. Variance of group means is on a different scale from observation-level
   variance unless weighting and nesting are handled explicitly.
2. Month, scheme, and category effects overlap and are not orthogonal in the
   observed panel.
3. Category is often nested within scheme, so scheme and category terms are
   not separately identified in the same way as orthogonal ANOVA factors.
4. Comparing standalone variances of means can overstate the importance of
   common market movement and understate residual or cross-scheme variation.

## Corrected estimand

The corrected analysis asks:

- how much sample variation is absorbed by month indicators alone?
- how much is absorbed by scheme indicators alone?
- how much incremental variation do month indicators absorb after accounting
  for scheme indicators?
- how much persistent between-scheme variation exists relative to total and
  within-scheme variation?

## Corrected models

The panel diagnostics now estimate:

- Model A: `return_it = intercept + error_it`
- Model B: `return_it = intercept + month_t + error_it`
- Model C: `return_it = intercept + scheme_i + error_it`
- Model D: `return_it = intercept + month_t + scheme_i + error_it`
- Supplement: `return_it = intercept + category_c + error_it`

Reported statistics:

- total sum of squares
- residual sum of squares
- R-squared
- adjusted R-squared where defined
- partial R-squared from nested models
- weighted between-scheme and within-scheme sum-of-squares decomposition
- counts of observations, schemes, months, and categories
- balanced-versus-unbalanced panel status

## Interpretation guidance

Approved wording:

- "Month fixed effects absorb substantial common return movement in this
  sample."
- "Scheme fixed effects capture persistent cross-scheme differences."
- "Category effects are reported separately and may be nested within scheme."
- "These are in-sample associations, not causal effects."

Disallowed wording:

- "Month explains X percent of variance" unless the precise estimand is
  defined and validated for that statement.
- additive claims that month, scheme, and category shares sum to total
  explained variance when the method does not support that interpretation.

## Replacement narrative

Use wording like this in reports:

> The corrected panel diagnostics show that calendar-month indicators absorb a
> large share of common within-sample return movement, while persistent
> differences across schemes explain a smaller but non-zero share. These are
> descriptive fixed-effects results for an unbalanced panel and should not be
> interpreted as causal effects or as mutually additive variance shares.
