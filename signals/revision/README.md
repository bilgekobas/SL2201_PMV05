# Current manuscript analyses

[Main session contrasts and paired effect sizes](../paper/all_contrasts.csv) · [PMV sensitivity estimates](pmv_contrasts.csv) · [Half-hour changes](contrasts_30.csv) · [Figures](Figures)

All 88 sessions remain eligible. The 83 recorded endpoint votes and signal-specific quality requirements are unchanged. The Word drafts remain local.

## Reproduction

From the repository root, complete the [session analysis](../paper/README.md#reproduce-from-the-repository-root) through signals/paper.py, then run the following commands with the same Python environment.

```sh
python signals/pmv_bands.py
python signals/check_bands.py
python signals/half_hour.py
python signals/half_verify.py
python signals/half_plots.py
python signals/paired_subgroups.py
python signals/sex_models.py
python signals/check_sex.py
python signals/figure6.py
```

## Section S13 and Tables S14–S16

The PMV checks use unrounded session medians from eligible timestamps. Each morning and afternoon qualifies independently. Symmetric inclusive ranges around +0.50 retain 81 sessions at ±0.15, 78 at ±0.10 and 47 at ±0.05. These overlapping subsets were chosen post hoc. PMV and SET are absent from the model predictors.

- [Sample sizes](pmv_sizes.csv) and [coverage](pmv_coverage.csv) give session and vote counts. Cooler denotes a preference vote below zero.
- [Pairing](pmv_pairs.csv) counts people by outcome. T24 means participants contributing to both T2 and T4 in either period. The mixed models use all available observations.
- [Contrasts](pmv_contrasts.csv) includes six comparisons for each of seven outcomes under four inclusion rules. Higher preference categories indicate a warmer preference. Confidence intervals are pointwise. Holm adjustments apply separately within each subset, with 18 vote comparisons and the original 30 physiology slots including six conservative placeholders for retired LF/HF tests. There is no adjustment across bands.
- [Diagnostics](pmv_diagnostics.csv) includes variance estimates and ordinal integration checks. Near-zero visit variance and limited pairing warrant caution. The narrowest range retains only five people with votes in both T2 and T4.

## Within-session changes

The main trajectories use half-hour intervals with at least ten usable timestamps. The [15-minute sensitivity analysis](contrasts_15.csv) requires five. Conductance changes use µS. Session models still use log conductance. For each period definition the 30-minute Holm families contain 60 within-configuration and 90 between-configuration tests. Corresponding 15-minute families contain 132 and 198 tests. First threshold crossings are descriptive.

[Figure 5](Figures/Changes-Pooled.svg) shows pooled changes and [Figure 6a](Figures/Figure-6a.svg) shows period estimates. [First versus last](first_last.csv) includes 12 pooled contrasts. The paired g estimates use participant differences.

## Sex and period comparisons

[Figure 6a](Figures/Figure-6a.svg) shows the original within-person period contrasts for 11 adults. [Figure 6b](Figures/Figure-6b.svg) compares five women and six men across T1–T4. Both figures use matched scales, pointwise 95% CIs and geometric means on a logarithmic axis for EDA. Labels show Hedges’ g and Holm-adjusted model p when |g| ≥ 0.50 or adjusted p ≤ 0.10. The standardized effects use paired differences for panel a and independent groups for panel b. Model-periods.svg is the earlier single-panel version. To regenerate PNGs from the SVGs, run `python signals/render6.py` with Pillow and the Arial family installed.

- [Table S18](paired_subgroups.csv) shows unadjusted within-person differences or conductance ratios, by period and sex. Each person contributes once per comparison.
- [Figure 6b levels](sex_adjusted_levels.csv) average over periods and visit orders. The exploratory REML model adds sex and configuration × sex to configuration, period, configuration × period and categorical order, with participant and nested visit intercepts. It assumes a common sex contrast across periods. All 88 sessions contributed to each of the three outcomes.
- [Tables S19 and S21](sex_contrasts.csv) compare men with women. Overall averages equally over configurations. Within compares groups in one configuration. Interaction compares the first configuration relative to the second in men versus women. EDA uses log values, so the back-transformed interaction is a ratio of ratios. Pointwise model intervals use an approximate t reference with 9 degrees of freedom. Separate Holm families cover 3 overall, 12 within-configuration and 18 pairwise interaction tests. The g estimates use participant summaries and pooled group SDs without visit-order adjustment. Intervals for the standardized effect invert the noncentral t distribution.
- [Table S20](sex_omnibus.csv) jointly tests the three interaction coefficients with the sex term retained. The exploratory Wald F reference uses 3 and 9 degrees of freedom. A sensitivity check permutes intact person profiles across all 462 assignments after removing person means and retaining the order covariates. It assumes exchangeable centered profiles. Each method uses a three-outcome Holm family.

The difference in overall conductance is imprecise. None of the joint interaction tests resolved a difference in response to configurations. Small groups preclude an equivalence conclusion.

## Pulse sensitivity analysis

Table S17 uses [coverage](ibi_coverage.csv), [summary](ibi_summary.csv), [overlap](ibi_overlap.csv) and [model refits](ibi_refits.csv). The reconstructed series is rmssd and the direct E4 interval series is ibi85 (85% temporal coverage). The table uses minimum = 1 accepted start per session. Matched comparisons use identical starts. Starts can overlap and are not independent. Both series come from one wrist device.

To reproduce the IBI check with authorized raw archives after preparation, run `python signals/ibi_check.py PATH_TO_MUNICH_ZIPS`. Only aggregate outputs are published. Raw archives, exploratory exposure prediction and local manuscript drafts are excluded.
