# WWMW field map

The [dictionary](../metadata/dictionary.csv) doubles as the crosswalk. Filter tier to exclude local entries, then select the relevant group. The field column gives the CSV identifier and definition gives the source label. Coding guidance preserves examples from the source. These examples are not exhaustive enumerations. Additional notes may identify a suitable instrument. The [provenance vocabulary](provenance_codes.csv) describes why a value is absent or inherited.

| Source table | Template destination | All rows | Exactly Tier 1 |
|---|---|---:|---:|
| Experiment | [experiment.csv](../metadata/experiment.csv) | 82 | 56 |
| Participant | [participants.csv](../metadata/participants.csv) | 41 | 15 |
| Session | [sessions.csv](../metadata/sessions.csv) | 39 | 14 |
| Device registry | [devices.csv](../metadata/devices.csv) | 13 | 7 |
| Calibration log | [calibrations.csv](../metadata/calibrations.csv) | 13 | 3 |
| **Total** | | **188** | **95** |

The source is Bilge Kobas, [Why We Measure What, How, and Where](https://github.com/bilgekobas/WhyWeMeasureWhat/tree/fce92909675c58f4e6c9f5bebe730d75246dd06d/book/content/sample-checklists-schemas), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapted dictionary uses short column names, plain-text labels and selected units. The source tiers are unchanged. The additional local fields, link tables and checks implement SenseLab conventions. See [Kobas, Building and Environment 306, 115269, §5.2.2](https://doi.org/10.1016/j.buildenv.2026.115269).

## Interpreting a check

Tier 1 fields are checked on records that exist. A reason can account for an absent field. A Tier 1 check cannot decide whether a device or a participant is missing entirely. Review the inventory against the protocol. Conditional, mixed, recommended and specialised fields require a study-specific decision. Document it in [the study record](../protocol/applicability.md). The framework is provisional. No check certifies scientific validity or release permission.
