# Reprocessed wrist signals

## Current 15-minute analysis

[Reproduction instructions and analysis notes](paper/README.md) · [Full contrast table](paper/all_contrasts.csv) · [Figures](paper/figures)

The current manuscript uses Empatica device HR alongside separate pulse quality checks, includes thermal preference in the ordinal mixed models and pools all endpoint votes in the figures. RMSSD is supplementary. The workflow below this block preserves the earlier analysis for comparison.

![Thermal votes across all sessions](paper/figures/Votes.svg)

## Earlier workflow

[Scenario plot](results/scenario.svg) · [Session contrasts](results/session_contrasts.csv) · [Processed values](processed.csv) · [Coverage by session](results/coverage.csv)

## Earlier effect sizes

[All 42 contrasts](results/effect_sizes.csv) · [Paired effect plot](results/Figure_4.png) · [Changes from the first half-hour](results/Figure_5.png) · [Period effects](results/Figure_6.png)

The **Model estimate** columns give mixed-model differences in °C or bpm, geometric mean ratios for EDA and pulse variability, and conditional odds ratios for a higher vote. **Estimate** gives a separate, directly paired comparison. Each participant contributes their mean difference over available matched periods. For votes we use the net probability of a higher category, counting ties as zero.

**Paired g** is the mean within-participant difference divided by the sample SD of differences and multiplied by the exact small-sample Hedges correction. Standardization uses log differences for ratio outcomes. The noncentral t interval targets the population standardized difference. We require three or more matched participants and a nonzero SD. The paired estimator omits visit-order adjustment and can cover fewer participants than the mixed model. No standardized effects are assigned to ordinal votes. The n column counts matched people. Missing values indicate insufficient support. All intervals are pointwise. Model Holm p is adjusted across the 30 physiology or 12 vote contrasts.

![Matched within-participant effects](results/Figure_4.png)

## Findings

Across 30 physiological scenario contrasts, none passed Holm correction in the session mixed models. The RMSSD T4/T2 ratio was 0.958 (95% CI 0.675–1.360). The earlier T2–T4 finding did not persist. Selective loss of observations and wide intervals preclude concluding equivalence.

| Outcome | Unique starts | Sessions of 88 | People of 11 | T4 compared with T2, pointwise 95% CI | Holm p |
|---|---:|---:|---:|---|---:|
| Wrist temperature | 14,804 | 88 | 11 | +0.94 °C (0.15 to 1.73) | .710 |
| Tonic EDA | 14,573 | 88 | 11 | 3.25× (1.33 to 7.91) | .439 |
| Pulse rate | 1,862 | 65 | 11 | −0.62 bpm (−6.58 to 5.34) | 1 |
| RMSSD | 512 | 57 | 11 | 0.96× (0.67 to 1.36) | 1 |
| LF/HF | 187 | 23 | 9 | 1.39× (0.44 to 4.39) | 1 |

The session models estimated lower afternoon RMSSD in T2 and T4 (ratios 0.568 and 0.690, within-scenario Holm p .031 and .015). Only two T2 and seven T4 participants supplied paired morning/afternoon values. Neither effect survived correction in the paired analysis. Both LF/HF random intercept variances reached zero. Treat sparse results as exploratory.

## Reproduce from public files

From the repository root with Python 3.12 and an activated virtual environment, run

```sh
python -m pip install -r reproduction/requirements.txt
python signals/analysis.py
python signals/verify.py
```

The analysis downloads the two checksum-verified [Zenodo files](https://doi.org/10.5281/zenodo.16898458) to reproduction/inputs. For offline use place those files there first. It computes SET, substitutes the five reprocessed signals independently, and runs all numerical stages. Temporary linked records stay in ignored signals/work. Do not use other archived signal fields from the intermediate file as reprocessed endpoints. The separate reproduction/run.py retains the historical manuscript workflow. The current signal analysis uses PMV and SET only as exposure descriptors and outcomes. Neither index enters the response models as a covariate.

To recreate the publication graphics after the analysis, install Pillow and ensure Arial or DejaVu Sans is available. Run python signals/figures.py. The optional figure script uses the saved numerical results. The main text uses the T1 comparisons and a secondary T4 versus T2 contrast. The remaining contrasts appear in the supplement.

## Rebuild from restricted recordings

Run the prepare stage first to obtain the timeline. Authorized users can then pass the directory of Munich ZIP files to the preprocessing script. Each ZIP must contain the original BVP.csv, HR.csv, IBI.csv, TEMP.csv and EDA.csv with timestamp headers. No raw archives are included.

```sh
python signals/analysis.py prepare
python signals/preprocess.py "/path/to/SenseLab_Munich" --output signals/work/check.csv
```

Compare check.csv with processed.csv before replacing it and running the public workflow. Two raw runs produced identical files on the study machine. Minor floating-point differences are possible elsewhere. The script checks one recording per UTC recording date and one participant per study date. The timeline selects 44 dates. This mapping is specific to this experiment.

### Data dictionary and quality rules

The row column indexes the original 20,036-row CSV from zero, before exclusions. Missing output indicates insufficient data. Analysis uses in-lab non-break starts at minutes 0–179. Repeated participant, condition, period and timestamp entries are pooled by median, leaving 14,878 distinct starts. Windows run forward from the timestamp and can extend beyond a condition or break boundary. Overlapping windows are dependent.

- **skin_c** and **tonic_us** are medians over 60 s of 4 Hz wrist temperature (°C) and tonic conductance (µS). Screen temperature outside 25–40 °C and EDA outside 0.05–60 µS. Flag steps above 1 °C/s or 10 µS/s, missing samples and five seconds on either side. Filter each surviving run of at least 30 s separately using a second-order forward-backward Butterworth low-pass at 0.1 Hz for temperature and 0.05 Hz for tonic EDA. Require at least 216 of 240 samples and no gap over five seconds. temp_n and eda_n count usable samples. These are exploratory study-specific thresholds. The low-frequency EDA component is a tonic proxy. See [Kleckner et al.](https://doi.org/10.1109/TBME.2017.2758643) for related artifact-screening principles.
- **Pulse detection** uses 64 Hz BVP, third-order 0.5–5 Hz zero-phase filtering, adaptive prominence, quadratic peak timing and local pulse templates. Remove weak extra peaks when the two short intervals together match local timing. Require 333–1500 ms intervals, within 20% of the 11-interval local median and template correlations ≥0.8, or within 12% with correlations ≥0.65. No interpolation enters RMSSD.
- **hr_bpm** uses 60,000 divided by mean accepted interval in ms over 240 s. Require 70% temporal coverage and agreement within 5 bpm with the same device's mean HR. This is an internal check. No independent ECG was available.
- **rmssd_ms** uses 120 s, ≥85% accepted pulse duration, ≥80% device interval duration, the same HR check, ≥100 adjacent interval pairs in both streams and no gap over 10 s. Compute successive differences only across consecutive accepted intervals. Device IBI continuity uses 2 ms tolerance. **lf_hf** uses 240 s, the same thresholds and a five-second gap limit. Interpolate at 4 Hz, apply Welch with 128 s segments, linear detrending and 50% overlap, then integrate 0.04–0.15 and 0.15–0.40 Hz.
- Suffixes 60, 120 and 240 indicate seconds. coverage and device_coverage are fractions, pairs is the smaller adjacent-pair count, and gap is the longest time between valid interval endpoints including boundaries in seconds. sensitivity columns contain RMSSD in ms with scaled pair minima 25/50/100 and gap limits 2.5/5/10 s. Do not pool durations.

### Analyses and limits

The primary runner reuses the numbered project modules with missing-data support. Each stage can be run separately by name after prepare. Results are in [results](results).

| Stage | Outputs and interpretation |
|---|---|
| sessions | Session medians, fixed scenario × period and categorical visit order, random participant and nested visit intercepts. Continuous REML, log EDA/RMSSD/LF/HF, cumulative-logit models for 83 questionnaire endpoints. Session contrasts use Holm adjustment by outcome family and comparison type. |
| effects | Exact paired sign flips, bootstrap intervals, paired effect sizes, visit counts, 30- and 10-minute changes from the first 30 minutes. Unsupported tests are blank. |
| trajectory, interaction | Continuous-time AR(1) with participant, visit and session intercepts, actual clock gaps and participant deletion covariance. Full three-way period interactions and five-minute thinning are separate checks. Holm adjustment covers fitted contrasts. |
| categorical | Thirty-minute cells with ≥10 observations, changes from the first bin, all six pairs and period interactions. Only temperature and EDA supported the full design. |
| sensitivity | Scenario-dependent residual variance, exclusion of first visits, exposure checks and innovation correlations. Check the diagnostics alongside estimates. |
| legacy | Original-unit baseline sensitivity with correlated scenario slopes and a random-intercept variant. Five-minute means except HR, endpoint-specific IQR filtering to avoid complete-case loss, six-pair BH adjustment. Near-zero covariance eigenvalues indicate singular fits. |
| exploratory | Sex contrasts with and without period interactions using session medians and nested intercepts. These are exploratory extensions, not identical to the older sex-specific scripts. |
| reporting | Manuscript effect sizes and [supplementary participant validation](results/participant_validation.csv). |
| plots | Current scenario plot and supported categorical figures. Archived manuscript layouts retain their historical values. |

LF/HF failed the participant-deletion rank check for continuous trajectories. Five-minute RMSSD and LF/HF interactions and the cardiac categorical fits were also unsupported. See ar1_unavailable.csv and the interaction and categorical diagnostics. No missing cardiac values were filled from the archived data. The previous 464-window subset used the old complete-case filter. All 464 values agree with the new processing. The independent timeline retains 48 additional RMSSD starts. previous_sample.csv records the older row keys. [Earlier experiments](experiments) are separate from the final analysis.

## Supplementary validation

For each outcome reporting.py holds out one participant at a time and refits the primary model. Predictions for a new person use fixed effects for continuous outcomes and integrate over both intercepts for ordered votes. References are the training mean on the analysis scale and the training category frequencies. Continuous scores are the square root of the equally weighted mean of participant MSEs. Ranked probability scores sum squared cumulative probability errors over thresholds before averaging within participant. A vote category absent from a training fold receives zero probability. Smaller scores are better within each outcome. The wins column counts folds favoring the fitted model. LF/HF included only six full-rank training splits among nine people. Scores are exploratory internal checks.
