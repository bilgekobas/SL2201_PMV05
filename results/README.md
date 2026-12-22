# Current manuscript analyses

The current analysis uses centred five-minute means for wrist temperature, tonic EDA and device HR after the interruption exclusions. Each mean uses the current minute and up to two contiguous valid neighbours on each side. Session boundaries, excluded minutes and missing values stop the window. No values are imputed. Exposure variables, questionnaires and pulse variability retain their original resolution.

[Table S28 and early-window sensitivity](baseline/README.md)

**[Open the interactive overview](https://bilgekobas.github.io/SL2201_PMV05/)** · [Download an offline copy](https://github.com/bilgekobas/SL2201_PMV05/raw/refs/heads/main/results/overview.html)

Compare T1–T4 across 88 sessions, 83 questionnaires and 14,579 eligible minutes. Filter by configuration, period or sex, switch signal resolution, or group the trend lines. The session table reports medians and cooling requests. Each signal has its own valid count.

[Within-session trajectories](https://bilgekobas.github.io/SL2201_PMV05/#trajectories) show wrist temperature, tonic EDA and heart rate in 15- or 30-minute bins. Compare observed levels or change from the first bin, split by sex, time of day or both. Hover over a bin for estimates, intervals and observed participant counts.

[Match Figure 5](https://bilgekobas.github.io/SL2201_PMV05/#figure5) opens the pooled 30-minute modelled changes with pointwise 95% confidence intervals. Switch to Observed to compare participant averages on the same axes. Both 15- and 30-minute models support pooled or separate periods. Sex-specific curves and absolute levels are available as observed summaries only.

Modelled changes and interval limits come directly from the within-session rows in [30-minute contrasts](contrasts_30.csv) and [15-minute contrasts](contrasts_15.csv). The pooled model averages morning and afternoon changes equally. Observed intervals use the participant-level standard error and a two-sided t critical value with n − 1 degrees of freedom. They require at least three participants and nonzero variability. The first bin defines zero change. These intervals are pointwise and do not test differences between curves.

[Trajectory aggregation](../analysis/overview_curves.py) takes session medians with at least 5 or 10 valid minutes respectively. Change requires an eligible first bin in the same session. We average available periods within each participant before averaging participants. Each signal shares a scale across visible groups. The descriptive curves can differ from the fitted estimates in Figure 5. The generator checks both bin widths against the paired estimates and the 30-minute subgroup summaries against subgroups.csv.

The sortable Table 5 and the AR(1) results use the full analysis samples and stay fixed when you filter the plots. Plot R² describes the displayed points and ignores repeated measurements. The page embeds selected processed observations without participant IDs, dates or absolute timestamps.

[Main session contrasts and paired effect sizes](session/all_contrasts.csv) · [PMV sensitivity estimates](pmv_contrasts.csv) · [Half-hour changes](contrasts_30.csv) · [Figures](Figures)

All 88 sessions remain eligible. The 83 recorded endpoint votes and signal-specific quality requirements are unchanged. The Word drafts remain local.

## Reproduction

Run the [current workflow](../analysis/README.md) from the repository root. The [runner](../run_analysis.py) lists the stages in execution order. [Session models](session/README.md) supply the reference contrasts for the PMV checks.

## Section S13 and Tables S14–S16

The PMV checks use session medians at exported precision from eligible timestamps. Each morning and afternoon qualifies independently. Symmetric inclusive ranges around +0.50 retain 81 sessions at ±0.15, 78 at ±0.10 and 46 at ±0.05. These overlapping subsets were chosen post hoc. PMV and SET are absent from the model predictors.

- [Sample sizes](pmv_sizes.csv) and [coverage](pmv_coverage.csv) give session and vote counts. Cooler denotes a preference vote below zero.
- [Pairing](pmv_pairs.csv) counts people by outcome. T24 means participants contributing to both T2 and T4 in either period. The mixed models use all available observations.
- [Contrasts](pmv_contrasts.csv) includes six comparisons for each of seven outcomes under four inclusion rules. Higher preference categories indicate a warmer preference. Confidence intervals are pointwise. Holm adjustments apply separately within each subset, with 18 vote comparisons and the original 30 physiology slots including six conservative placeholders for retired LF/HF tests. There is no adjustment across bands.
- [Diagnostics](pmv_diagnostics.csv) includes variance estimates and ordinal integration checks. Near-zero visit variance and limited pairing warrant caution. The narrowest range retains only five people with votes in both T2 and T4.

## Within-session changes

The main trajectories use half-hour intervals with at least ten usable timestamps. The [15-minute sensitivity analysis](contrasts_15.csv) requires five. Conductance changes use µS. Session models still use log conductance. For each period definition the 30-minute Holm families contain 60 within-configuration and 90 between-configuration tests. Corresponding 15-minute families contain 132 and 198 tests. First threshold crossings are descriptive.

[Figure 5](Figures/Changes-Pooled.svg) shows pooled changes and [Figure 6](Figures/Figure-6.svg) shows period estimates. [First versus last](first_last.csv) includes 12 pooled contrasts. The paired g estimates use participant differences.

## Sex and period comparisons

[Figure 6](Figures/Figure-6.svg) shows the original within-person period contrasts for 11 adults. [Figure 7](Figures/Figure-7.svg) compares five women and six men across T1–T4. Both figures use matched scales, pointwise 95% CIs and geometric means on a logarithmic axis for EDA. Labels show Hedges’ g and Holm-adjusted model p when |g| ≥ 0.50 or adjusted p ≤ 0.10. The standardized effects use paired differences for Figure 6 and independent groups for Figure 7. To regenerate PNGs from the SVGs, run `python analysis/render6.py` with Pillow and Arial or Liberation Sans installed.

- [Table S18](paired_subgroups.csv) shows unadjusted within-person differences or conductance ratios, by period and sex. Each person contributes once per comparison.
- [Figure 7 levels](sex_adjusted_levels.csv) average over periods and visit orders. The exploratory REML model adds sex and configuration × sex to configuration, period, configuration × period and categorical order, with participant and nested visit intercepts. It assumes a common sex contrast across periods. All 88 sessions contributed to each of the three outcomes.
- [Tables S19 and S21](sex_contrasts.csv) compare men with women. Overall averages equally over configurations. Within compares groups in one configuration. Interaction compares the first configuration relative to the second in men versus women. EDA uses log values, so the back-transformed interaction is a ratio of ratios. Pointwise model intervals use an approximate t reference with 9 degrees of freedom. Separate Holm families cover 3 overall, 12 within-configuration and 18 pairwise interaction tests. The g estimates use participant summaries and pooled group SDs without visit-order adjustment. Intervals for the standardized effect invert the noncentral t distribution.
- [Table S20](sex_omnibus.csv) jointly tests the three interaction coefficients with the sex term retained. The exploratory Wald F reference uses 3 and 9 degrees of freedom. A sensitivity check permutes intact person profiles across all 462 assignments after removing person means and retaining the order covariates. It assumes exchangeable centered profiles. Each method uses a three-outcome Holm family.

The difference in overall conductance is imprecise. None of the joint interaction tests resolved a difference in response to configurations. Small groups preclude an equivalence conclusion.

## Pulse sensitivity analysis

Table S17 uses [coverage](ibi_coverage.csv), [summary](ibi_summary.csv), [overlap](ibi_overlap.csv) and [model refits](ibi_refits.csv). The reconstructed series is rmssd and the direct E4 interval series is ibi85 (85% temporal coverage). The table uses minimum = 1 accepted start per session. Matched comparisons use identical starts. Starts can overlap and are not independent. Both series come from one wrist device.

To reproduce the IBI check with authorized raw archives after preparation, run `python analysis/ibi_check.py PATH_TO_MUNICH_ZIPS`. Only aggregate outputs are published. The [raw E4 archives](../data/raw/empatica_e4) supply both streams.


## Table 5 and Sections S17–S19

[Section S17](period/block.csv) compares archived results with the session models. The four-degree-of-freedom test jointly assesses sex × period and configuration × sex × period. See the [period estimates](period/period.csv) and [absolute EDA changes](period/eda_changes.csv). Figures 6 and 7 supersede the archived 6a and 6b files. [Figure 8](Figures/Votes.svg) covers thermal votes.

[Table 5 and S25](table5.csv) use nested maximum-likelihood models with categorical visit order and intercepts for participant and visit within participant. Main effects use the additive model. Two-way terms use the model with all two-way interactions. The three-way comparison adds that interaction to the two-way model. Each term has a separate reduced model. Holm adjustment covers seven terms across three outcomes. The session EDA response is log transformed.

[Fit details](table5_fits.csv) support the marginal R² calculation. The denominator adds estimated random-effect and residual variances to the sample variance of fixed predictions. Delta is full minus reduced marginal R². Cohen’s f equals sqrt(delta / (1 − full marginal R²)). Contributions do not add to total R². The paired Hedges’ g values elsewhere describe individual contrasts. [Table S26](period_check.csv) averages four afternoon-minus-morning differences per person, then tests all 2,048 sign patterns under symmetry, with Holm adjustment over three outcomes.

[Table S27](serial/results.csv) repeats the joint S17 test using minute-level EDA. The matched fits use 14,087 starts. AR(1) correlation decays with elapsed minutes and resets between sessions. Extended fits include 14,283 valid starts, visit order and additional visit and session intercepts. These exploratory p-values are unadjusted. For the matched raw-scale models the nominal p-value changed from below 0.001 to 0.951 with AR(1). Residual lag-one correlation after whitening was 0.537. Overlapping means leave substantial dependence. The [same analysis without smoothing](serial_unsmoothed/results.csv) gave AR(1) p = 0.765 and lag-one residual correlation −0.042. Session models remain the primary evidence.

For comparison with the archived analysis, R2_reduced, R2_full, delta_R2 and f in serial/results.csv use the variance of fitted random contributions. Table S27 and the overview use variance_component_delta and the full model component_R2 in [diagnostics](serial/diagnostics.csv) with the formula above, averaging random-effect variance over the observed design. See the [independent numerical check](serial/independent_check.csv). The [overview generator](../analysis/overview.py) combines the processed data, model tables and [HTML template](../analysis/overview_template.html).
