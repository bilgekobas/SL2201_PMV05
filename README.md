# Physiological responses to slightly warm office cooling configurations

**SL2201 · SenseLab · PMV +0.50**
Eleven adults completed four visits each. Every visit included morning and afternoon exposures. The current manuscript uses 30-minute trajectories, with 15-minute bins as a sensitivity analysis.

The current analysis uses centred five-minute means for wrist temperature, tonic EDA and device HR after the interruption exclusions. Each mean uses the current minute and up to two contiguous valid neighbours on each side. Session boundaries, excluded minutes and missing values stop the window. No values are imputed. Exposure variables, questionnaires and pulse variability retain their original resolution.

[Early-window comparisons](https://bilgekobas.github.io/SL2201_PMV05/#baseline) · [Methods and results](results/baseline/README.md) · [Unsmoothed EDA check](results/serial_unsmoothed/results.csv)

The current GitHub analysis postdates the archived v4 release. Use this checkout to reproduce the smoothed results.

**Cite the dataset** · Bilge Kobas and Sebastian Clark Koth (2026). [SL2201-PMV05: Raw Empatica E4 recordings and processed dataset](https://doi.org/10.5281/zenodo.25508631) (v4). Zenodo. The deposit includes all 44 raw recordings, the processed data, the eligibility ledger and a reproducibility package. The raw and processed data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Start here | Contents |
|---|---|
| [Primary dataset](data/analysis_minutes.csv) · [Break intervals](analysis/primary/breaks.csv) · [Selection rules](analysis/primary/README.md) | 14,579 eligible minutes after recorded and inferred interruptions and their buffers |
| [Run the analysis](run_analysis.py) · [Instructions](analysis/README.md) | Session models, trajectories, sensitivity analyses and checks |
| [Results](results/README.md) · [Session contrasts](results/session/all_contrasts.csv) · [Figures](results/Figures) | Current manuscript and supplements |
| [Reusable data](data/README.md) · [Minute grid](data/minutes.csv) · [Endpoint votes](data/endpoint_votes.csv) | Processed observations, relative times and session-level responses |
| [Experiment](metadata/experiment.csv) · [Participants](metadata/participants.csv) · [Sessions](metadata/sessions.csv) | Study keys, configuration, visit order and period |
| [Protocol](protocol/README.md) · [WWMW field map](reference/README.md) · [Validation](qc/README.md) · [Coverage](qc/coverage.csv) | Definitions, source limitations and missingness |
| [Empatica E4 archives](data/raw/empatica_e4) · [Inventory](data/raw/empatica_e4/manifest.csv) | 44 SenseLab visit recordings, channel files and SHA-256 checksums |
| [Session medians](data/session_metrics.csv) · [Reusable climate fields](data/README.md) | Supplementary ISO estimates and coverage. The manuscript uses archived exposures. |
| [Archive](archive/README.md) | Previous scripts, model reports, figures and text outputs |

The current [manuscript preprocessing](analysis/README.md) supplies the participant, session and measurement tables. The upstream data are adapted from Bilge Kobas and Sebastian Clark Koth, [SL2201-PMV05: Processed Dataset, v3](https://doi.org/10.5281/zenodo.16906420), Zenodo (2025), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [source and timing notes](metadata/README.md). The [SenseLab template](https://github.com/bilgekobas/SenseLab_Experiment_Template/tree/f888b6f3df8c9bf7bcf75247c2ee59a6759a6e77) extends the WWMW metadata framework with linked measurements, quality checks and analysis code. See [reporting limitations](protocol/applicability.md).

## Interactive overview

**[Open the interactive overview](https://bilgekobas.github.io/SL2201_PMV05/)** · [Download an offline copy](https://github.com/bilgekobas/SL2201_PMV05/raw/refs/heads/main/results/overview.html)

Compare T1–T4 across 88 sessions, 83 questionnaires and 14,579 eligible minutes. Filter by configuration, period or sex, switch signal resolution, or group the trend lines. The session table reports medians and cooling requests. Each signal has its own valid count.

[Within-session trajectories](https://bilgekobas.github.io/SL2201_PMV05/#trajectories) show wrist temperature, tonic EDA and heart rate in 15- or 30-minute bins. Compare observed levels or change from the first bin, split by sex, time of day or both. Hover over a bin for estimates, intervals and observed participant counts.

[Match Figure 5](https://bilgekobas.github.io/SL2201_PMV05/#figure5) opens the pooled 30-minute modelled changes with pointwise 95% confidence intervals. Switch to Observed to compare participant averages on the same axes. Both 15- and 30-minute models support pooled or separate periods. Sex-specific curves and absolute levels are available as observed summaries only.

The sortable Table 5 and the AR(1) results use the full analysis samples and stay fixed when you filter the plots. Plot R² describes the displayed points and ignores repeated measurements. The page embeds selected processed observations without participant IDs, dates or absolute timestamps.

## Current manuscript

[Methods and results sections](manuscript/manuscript.qmd) · [Supplementary methods and findings](manuscript/supplement/supplement.qmd) · [Tables](results/tables/README.md)

[Table 5](results/table5.csv) · [Participant-level check](results/period_check.csv) · [Minute-level EDA sensitivity](results/serial/results.csv) · [Figure 8 • Thermal votes](results/Figures/Votes.svg)

[Reproduce the revision](results/README.md) · [PMV sensitivity analyses](results/pmv_contrasts.csv) · [Current figures](results/Figures)

The main analysis retains all 88 sessions. Supplementary Section S13 examines three symmetric ranges of achieved session PMV around +0.50. The main trajectories use 30-minute intervals, with 15-minute intervals in sensitivity analyses.

[Figure 6 • Time of day](results/Figures/Figure-6.svg) · [Figure 7 • Sex](results/Figures/Figure-7.svg) · [Interaction tests](results/sex_omnibus.csv)

The exploratory sex comparison separates differences in overall levels from differences in response across configurations. See [Tables S17–S21 and reproduction instructions](results/README.md#sex-and-period-comparisons).
