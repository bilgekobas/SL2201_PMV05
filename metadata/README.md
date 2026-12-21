# SL2201 metadata sources

[Participants](participants.csv) and [sessions](sessions.csv) come from the current manuscript preparation, using the same in-lab, non-break minutes 0–179 as the signal analysis. [Export](../scripts/export.py) verifies within-person consistency before extracting age, recorded sex, height, weight, BMI and BSA. The preparation uses revised wrist signals and device HR. See [source inventory](sources.csv).

The [Zenodo v3 deposit](https://doi.org/10.5281/zenodo.16906420) supplies the upstream combined CSV and responses. Its combined CSV has the same checksum as [v1](https://doi.org/10.5281/zenodo.16898458). Its questionnaire workbook matches the tracked copy. Zenodo version numbers describe the deposit. The current signal processing is maintained here.

Session dates and clocks use local Europe/Berlin time at minute resolution. The start in actual_start is the unique local clock time minus elapsed minutes within each session, consistent with the vote matching method. first_clock and last_clock bound the retained measurements. Neither the last measurement nor the 180-minute analysis limit establishes departure, so actual_end is empty. The prescribed clothing includes 0.01 clo for the chair.

## Filling a study

Use one UTF-8 CSV per table. Leave unused tables with their headers. Use study-specific pseudonyms. Read [field definitions](dictionary.csv) by table, tier and group. Start with the study record, then add only the linked records required for the study.

## 1. Protocol and people

| Table | One record per | Relationship |
|---|---|---|
| experiment | protocol | exp_id. The participants and sessions counts include all records. primary_analysis_n is separate. |
| conditions | planned condition | condition_id links to sessions. Store phase timing in [schedule](../protocol/schedule.csv). |
| participants | participant within a study | part_id plus exp_id. Define sex precisely in sex_variable_definition. Keep cohort, thermal history and habitual sleep separate from visit state. |
| sessions | visit or condition | session_id links exp_id, part_id and condition_id. Use sequence_code for realised order. Keep biological modifiers, compliance and deviations specific to that visit. |

The actual start and end refer to the protocol visit. first_clock and last_clock describe the recording grid, which may extend into sleep. Use timezone and a consistent study time origin, including day offsets when crossing midnight. Use minutes=0 when no grid exists. Never infer a visit from a device start alone.

## 2. Acquisition and processing

| Table | What to record |
|---|---|
| device_models | One model_id per manufacturer and model. |
| model_signals | One model_signal_id for each model channel with principle, range, accuracy and supported sampling rates. |
| devices | One device_id per physical unit. The registry includes WWMW summary fields. Match brand and model to device_models. Keep serial numbers restricted. |
| calibrations | One calibration_id per verification event. Record the device, signal, method, reference, outcome and correction. Retain multiple events per device. |
| measurement_definitions | One measurement_id per planned signal, site and configuration. Link the model channel. Store actual planned sampling separately from device capability. |
| sensor_applications | One application_id per realised session interval, measurement definition and physical device. Link the applicable calibration and source. Blank override fields inherit the measurement defaults. Split intervals when assignments change. |
| sources | Link source_id to a governed resource reference and processing version. Keep credentials and identifying paths outside Git. |
| processing | One processing_id per versioned rule with software, window length and coverage threshold. |
| derived_metrics and metric_inputs | Give the formula or operational definition once. Add one input per row, referring to a direct measurement or upstream metric. |
| signal_links | Link each wide output column to its application or derived metric over an elapsed interval. Use separate rows when the source changes. |

Use seconds from the recording origin with inclusive start and exclusive end. In sessions.application_refs, list the matching application IDs separated by a vertical bar. The verifier checks the set against the actual assignments. For simultaneous sensors preserve separate channels in data/observations.csv. Record the selected channel in signal_links when creating a single minute column.

## 3. Questionnaires and tasks

Define one item per scale_id in questionnaires. Keep sensation, comfort, preference and acceptability separate. Define a performance test under task_id in tasks. Use administrations for an actual delivery and its overrides, referring to exactly one item or task. Link the result to data/surveys.csv, data/thermal_votes.csv or data/task_results.csv. Leave uninterpreted device presses in data/device_tags.csv.

## 4. Missingness and inheritance

For a keyed metadata record, place the [reason](../reference/provenance_codes.csv) in provenance.csv. Write the schema path without the extension, record key, field, code, optional source ID and a non-empty basis. Use one reason per record and field. A protocol-derived value remains in its original field. The other four reasons require an empty value. Use protocol_derived for the supplement's protocol-derived label.

Never use a missingness code in place of a primary key. Do not invent dates, model IDs or calibration events. Store withheld information in an access-controlled master and document public redactions separately. For gaps in time series, use QC exclusions and coverage.
