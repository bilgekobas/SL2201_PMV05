# SL2201 data

The current analysis uses centred five-minute means for wrist temperature, tonic EDA and device HR after the interruption exclusions. Each mean uses the current minute and up to two contiguous valid neighbours on each side. Session boundaries, excluded minutes and missing values stop the window. No values are imputed. Exposure variables, questionnaires and pulse variability retain their original resolution.

The source grid in minutes.csv retains the unsmoothed measurements. Use analysis_minutes.csv for the selected starts and analysis values. The columns skin_c, tonic_us and hr_bpm contain the smoothed values. The corresponding columns ending in _unsmoothed retain the original one-minute values. Session summaries use medians of the analysis values.

Join the [minute grid](minutes.csv) to [sessions](../metadata/sessions.csv) by session_id. Select valid_session = 1 for the 14,579 eligible starts. The 15,840-row grid includes 962 unobserved slots. Missing observations remain empty. Group duplicate timestamps by median before analysis. The [primary analysis file](analysis_minutes.csv) contains these same eligible rows joined to exposure_extra.csv at exported precision. The other 299 observed minutes remain in the full grid with valid_session = 0. Segment distinguishes pre_break, candidate_break and post_break. Recorded breaks are already missing from the source grid. The [event ledger](../analysis/primary/breaks.csv) identifies them.

- [Climate](climate.csv) retains manuscript operative temperature and PMV under archived_top_c and archived_pmv. Additional ISO calculations use the released MRT in [exposure_extra.csv](exposure_extra.csv), measured air speed for operative temperature and relative speed for PMV. The MRT derivation is not relabelled as an ISO correction. The range-checked PMV covers 7,270 of 14,579 eligible starts. Unrestricted estimates are flagged outside the model limits. QC paired_top_n refers to top_iso_c.
- [Physiology](physiology.csv) contains screened Empatica device HR, wrist temperature and the tonic EDA proxy. No phasic decomposition was added to the PMV analysis.
- [Additional variables](exposure_extra.csv) preserve mean radiant temperature (mrt, °C), predicted percentage dissatisfied (ppd, %), computed SET (SET_C, °C), supplementary pulse RMSSD (rmssd, ms) and pulse-derived HR (hr-clean, bpm).
- [Session metrics](session_metrics.csv) give signal medians and valid counts. [Endpoint responses](endpoint_votes.csv) include all 83 questionnaires. [Timed votes](thermal_votes.csv) contain three responses for each of the 48 questionnaires within the exposure. Do not concatenate the two tables.
- [Questionnaire definitions](../metadata/questionnaires.csv) give the coding. A negative TPV denotes preference for cooling. A preference does not establish an observed behavioural change.

# Measurement tables

Use UTF-8 CSV with a decimal point. Leave missing measurements empty. Use 1 and 0 for true and false. Reserve zero for a measured zero or a documented count. All time offsets refer to one session origin. Minute 0 covers seconds [0,60). Include overnight time in the declared recording duration when applicable.

| Table | One row per | Use |
|---|---|---|
| context | participant × session × minute | Clock, phase, break, conflict and eligibility. Use source_rows for the number of source records before deduplication. |
| climate | participant × session × minute | Room conditions, light, clothing, activity, comfort indices and confirmed presence |
| physiology | participant × session × minute | Screened values and usable sample counts. skin_c is wrist temperature. |
| observations | time × sensor × signal | Additional anatomical sites, concurrent devices, blood pressure, melatonin, glucose or performance |
| windows | interval × sensor × signal | RMSSD, LF/HF or other window estimates with coverage fractions |
| segments | continuous interval | Baseline, exposure, breaks, travel and sleep. Preserve actual elapsed time across midnight. |
| surveys and thermal_votes | response | Scale ID and value or defined categorical feedback |
| behaviour and device_tags | event | Clothing changes, drinking, breaks or uninterpreted device presses |
| session_metrics | session × segment × signal | Derived summaries with valid counts |

Set valid_session to 1 only for confirmed protocol minutes with in_room=1, on_break=0, conflict=0 and a named eligible segment. For an exposure-only analysis also select segment=exposure. Mark sleep and travel separately. Endpoint availability and QC exclusions still apply. The builder does not infer context from segments or apply exclusions automatically.

Use matched=1 for observed behaviour within the grid. Multiple events are joined with a vertical bar. Only feedback coded thermal_stress_button contributes to stress_presses. An absent press has no implied comfort score. Keep repeated responses at their actual times. Avoid many-to-many joins of time windows and minute records.

## Linking signals

Use one application_id for a directly recorded observation or window, or one metric_id for a derived result. Keep the two identifiers mutually exclusive. In metadata/signal_links.csv specify the output table and column for wide signals. Example table and field values are data/physiology and skin_c. Use elapsed seconds for the source interval. The builder assembles the supplied minute tables. It does not compute new metrics from raw observations or automatically apply calibration corrections.

## Recording inventory and usable data

Use recordings.csv for continuous channels. Record the overlap with the study grid in elapsed seconds, the channel rate and the sample count before quality screening. An unresolved physical unit may still have a verified model and signal definition. Leave application_id blank and set identity_status to unresolved in that case. Link untimed or event resources via metadata/resource_links.csv. Record limitations in qc/session_review.csv.

The build also creates qc/availability.csv. Each session and signal has separate counts for all minutes, eligible minutes, measured minutes, measured eligible minutes and eligible minutes paired with operative temperature. A zero count cannot distinguish an uncollected measure from complete signal loss. Consult the acquisition records. These counts apply to the shared minute columns. For additional windows or event streams use the native tables.


## Shared session summaries

[session_metrics.csv](session_metrics.csv) reports per-session medians and available minute counts for each supported signal with at least one valid observation. Filter to eligible minutes before computing medians. The main session models use the same eligible starts and exported precision. The [summary script](../scripts/session_metrics.py) keeps archived and range-checked estimates separate.
