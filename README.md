# Physiological responses to slightly warm office cooling configurations

**[Open the interactive overview](https://bilgekobas.github.io/SL2201_PMV05/)** · [Download an offline copy](https://github.com/bilgekobas/SL2201_PMV05/raw/refs/heads/main/signals/revision/overview.html)

Compare T1–T4 across 88 sessions, 83 questionnaires and 14,878 eligible minutes. Filter by configuration, period or sex, switch signal resolution, or group the trend lines. The session table reports medians and cooling requests. Each signal has its own valid count.

[Within-session trajectories](https://bilgekobas.github.io/SL2201_PMV05/#trajectories) show wrist temperature, tonic EDA and heart rate in 15- or 30-minute bins. Compare observed levels or change from the first bin, split by sex, time of day or both. Hover over a bin for estimates, intervals and observed participant counts.

[Match Figure 5](https://bilgekobas.github.io/SL2201_PMV05/#figure5) opens the pooled 30-minute modelled changes with pointwise 95% confidence intervals. Switch to Observed to compare participant averages on the same axes. Both 15- and 30-minute models support pooled or separate periods. Sex-specific curves and absolute levels are available as observed summaries only.

The sortable Table 5 and the AR(1) results use the full analysis samples and stay fixed when you filter the plots. Plot R² describes the displayed points and ignores repeated measurements. The page embeds selected processed observations without participant IDs, dates or absolute timestamps.

## Current manuscript

[Table 5](signals/revision/table5.csv) · [Participant-level check](signals/revision/period_check.csv) · [Minute-level EDA sensitivity](signals/revision/serial/results.csv) · [Figure 8 • Thermal votes](signals/revision/Figures/Votes.svg)

[Reproduce the revision](signals/revision/README.md) · [PMV sensitivity analyses](signals/revision/pmv_contrasts.csv) · [Current figures](signals/revision/Figures)

The main analysis retains all 88 sessions. Supplementary Section S13 examines three symmetric ranges of achieved session PMV around +0.50. The main trajectories use 30-minute intervals, with 15-minute intervals in sensitivity analyses.

[Figure 6 • Time of day](signals/revision/Figures/Figure-6.svg) · [Figure 7 • Sex](signals/revision/Figures/Figure-7.svg) · [Interaction tests](signals/revision/sex_omnibus.csv)

The exploratory sex comparison separates differences in overall levels from differences in response across configurations. See [Tables S17–S21 and reproduction instructions](signals/revision/README.md#sex-and-period-comparisons).

## Earlier 15-minute analysis

[Reproduction instructions and analysis notes](signals/paper/README.md) · [Full contrast table](signals/paper/all_contrasts.csv) · [Figures](signals/paper/figures)

This version uses Empatica device HR alongside separate pulse quality checks, includes thermal preference in the ordinal mixed models and pools all endpoint votes in the figures. RMSSD is supplementary. The workflow below this block preserves the earlier analysis for comparison.

![Thermal votes across all sessions](signals/paper/figures/Votes.svg)

## Earlier workflow

This repository accompanies a climate-chamber pilot comparing four office cooling configurations designed around a nominal predicted mean vote (PMV) of +0.5. Eleven adults (six male and five female) completed all four visits. Each visit included morning and afternoon sessions on the same date. The revised analysis uses minutes 0–179 of both exposures and keeps all 83 recorded endpoint questionnaires. T1 is the reference for scenario comparisons. Standard effective temperature (SET) is a complementary exposure metric.

## Reprocessed wrist signals

The [previous signal analysis](signals/README.md) includes raw preprocessing code, [processed measurements](signals/processed.csv), quality checks and [updated results](signals/results). Run these commands from the repository root with Python 3.12 in a virtual environment.

```sh
python -m pip install -r reproduction/requirements.txt
python signals/analysis.py
python signals/verify.py
```

[Model contrasts, paired Hedges’ g and 95% confidence intervals](signals/results/effect_sizes.csv)

![Paired standardized effects with 95% confidence intervals](signals/results/Figure_4.png)

The archived combined CSV is available through the verified Zenodo download. The earlier numbered scripts expect a copy in `01 Data`. To run those scripts, copy `reproduction/inputs/00_SL2201_CombinedData.csv` there after either workflow downloads the inputs. The earlier manuscript outputs remain available for comparison.

## Reproduce the archived revised analysis

Install Python 3.12 and run these commands from the repository root in an activated virtual environment.

```sh
python -m pip install -r reproduction/requirements.txt
python reproduction/run.py
```

The runner downloads and verifies the checksums of the two files in the [public Zenodo dataset](https://doi.org/10.5281/zenodo.16898458). For an offline run, place the same files in a directory and pass its path with `--inputs PATH`. The runner keeps the archived PMV and mean radiant temperature and regenerates SET with pythermalcomfort 3.4.3. It then runs the session, ordinal, paired continuous-time AR(1) analyses, and categorical 30-minute trajectory models and writes SVG figures, HTML tables and diagnostic files under `reproduction/Graphs/Reworked Results/`. Allow several minutes for the model fits. The categorical output folder includes all six pairwise effects, pointwise 95% intervals, the pooled descriptive Figure 5 and editable SVGs by signal. The numbered directories contain the historical analyses.

[Submission output map and verification notes](reproduction/VERIFICATION.md)
