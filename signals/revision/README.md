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
```

## Section S13 and Tables S14–S16

The PMV checks use unrounded session medians from eligible timestamps. Each morning and afternoon qualifies independently. Symmetric inclusive ranges around +0.50 retain 81 sessions at ±0.15, 78 at ±0.10 and 47 at ±0.05. These overlapping subsets were chosen post hoc. PMV and SET are absent from the model predictors.

- [Sample sizes](pmv_sizes.csv) and [coverage](pmv_coverage.csv) give session and vote counts. Cooler denotes a preference vote below zero.
- [Pairing](pmv_pairs.csv) counts people by outcome. T24 means participants contributing to both T2 and T4 in either period. The mixed models use all available observations.
- [Contrasts](pmv_contrasts.csv) includes six comparisons for each of seven outcomes under four inclusion rules. Higher preference categories indicate a warmer preference. Confidence intervals are pointwise. Holm adjustments apply separately within each subset, with 18 vote comparisons and the original 30 physiology slots including six conservative placeholders for retired LF/HF tests. There is no adjustment across bands.
- [Diagnostics](pmv_diagnostics.csv) includes variance estimates and ordinal integration checks. Near-zero visit variance and limited pairing warrant caution. The narrowest range retains only five people with votes in both T2 and T4.

## Within-session changes

The main trajectories use half-hour intervals with at least ten usable timestamps. The [15-minute sensitivity analysis](contrasts_15.csv) requires five. Conductance changes use µS. Session models still use log conductance. For each period definition the 30-minute Holm families contain 60 within-configuration and 90 between-configuration tests. Corresponding 15-minute families contain 132 and 198 tests. First threshold crossings are descriptive.

[Figure 5](Figures/Changes-Pooled.svg) shows pooled changes and [Figure 6](Figures/Model-periods.svg) shows period estimates. [First versus last](first_last.csv) includes 12 pooled contrasts. The paired g estimates use participant differences.
