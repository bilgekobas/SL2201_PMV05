# Office cooling pilot • 15-minute analysis

[Model and paired contrasts](all_contrasts.csv) · [Pooled votes](figures/Votes.svg) · [Physiology](figures/Physiology.svg) · [Change over time](figures/Changes-Pooled.svg) · [Period levels](figures/Periods.svg)

This directory contains the revised analysis of 11 adults, 44 visits, 88 exposure sessions and 83 questionnaires. The earlier results directory is a frozen analysis with different endpoints and time bins. Do not mix its HR values, vote adjustments or trajectories with this release. The PMV and SET exposure figure uses the unchanged descriptive exposure contrasts in that directory. Neither exposure index enters the response models.

## Reproduce from the repository root

Use Python 3.12. The prepare stage retrieves the checksum-verified Zenodo inputs when absent. For offline use follow the parent directory instructions.

```sh
python -m pip install -r reproduction/requirements.txt
python signals/analysis.py prepare
python signals/paper.py
python signals/plates.py
python signals/checks.py
```

The manuscript analysis reuses the tracked processed.csv and device_minutes.csv. To rebuild the latter from authorized raw Munich archives, run `python signals/device_hr.py PATH_TO_MUNICH_ZIPS` immediately after prepare. Do not publish raw ZIPs. Row numbers in device_minutes.csv refer to the prepared break-filtered timeline, distinct from the original combined CSV row numbering. The optional PNG renderer uses Pillow and the Arial family on Windows. Run `python signals/raster.py` for PNGs and local previews. The SVG files are portable. The Word drafts remain outside this research repository.

## Reading the outputs

- **Rate**. The device export contains one rate per second. Take a 60-second median if at least 54 readings are finite and between 40 and 200 bpm. Pool duplicated starts by median. The exploratory screen retained 14,875 of 14,878 eligible starts and all 88 sessions. This secondary outcome was selected after coverage review. In this directory hr-clean in fitted output keys and trajectory files refers to device HR. In coverage.csv device counts the new stream and hr-clean counts the archived reconstruction. The pulse and device columns of hr_sessions.csv distinguish both sources. These streams share a sensor and the pulse screen used agreement with device HR. Their comparison is not independent validation.
- **Session models**. Continuous session medians use the established nested REML specification. Thermal sensation, discomfort and preference use three separate cumulative-logit random-intercept models with configuration, period and categorical visit position. The questionnaire link reconciles two labels against the visit timeline. Preference ranges from −3 (much cooler) to +3 (much warmer). A smaller odds ratio indicates greater preference for cooling relative to the comparator. Preference was added after inspecting the distributions. Participant validation is in participant_validation.csv. The near-zero nested visit SD for preference and sparse category counts warrant caution.
- **Multiplicity and effect sizes**. There are 18 questionnaire scenario comparisons and three pooled period tests. Physiological scenario tests retain 30 slots, including six unused slots assigned p = 1 after LF/HF exclusion. Likewise there are 20 within-configuration period slots and 30 interaction slots. Paired Hedges’ g uses the SD across participant differences and a small-sample correction. Ratios use logs for standardization. Ordinal votes use net higher-vote probabilities with ties contributing zero. Confidence intervals are pointwise. Display labels use Holm p ≤ 0.10 or |g| ≥ 0.50. Only p ≤ 0.05 meets the testing criterion. Panel labels on sex plots compare periods or scenarios across participants, never strata against each other.
- **Trajectories**. Twelve 15-minute intervals require five usable starts each. All changes use minutes 0–14 of the same session. Categorical AR(1) fits include all interactions with period and configuration plus visit order and nested intercepts. Within each period definition, Holm adjustment covers 198 between-configuration differences in change and separately 132 within-configuration comparisons to the first bin. Reference rows have no test. paired_bins_15.csv contains the unadjusted matched estimates and their sample sizes. The sex plots use available reference and follow-up pairs for each point. Changes in composition limit comparisons. This resolution was chosen during exploration.
- **Other endpoints**. RMSSD is supplementary. The secondary device/pulse HR, minimum-window and skin robustness checks are in sensitivity.csv. Additional vote directions use two-sided exact sign flips of participant averages and separate Holm families of 18 and 36. Sleepiness uses the original 1–10 item. See vote_counts.csv, additional_counts.csv and context_summary.csv. No LF/HF inference is run in this release.
