# Release checks

The structural validation and [study checks](../scripts/check_release.py) cover 11 participant codes, 44 visits, 88 exposure sessions, 15,840 grid rows and 14,579 eligible timestamps. Of these, 14,576 have device HR. There are 83 endpoint questionnaires, including 48 with in-window timestamps. The [deviation log](deviations.csv) records exceptions.

[Exclusions](exclusions.csv) identify each additional removal with a half-open interval in seconds and a rule ID linked to the [event ledger](../analysis/primary/breaks.csv). The 75 recorded intervals were absent before this step. We removed their 225 buffer minutes and 74 further minutes for nine inferred interruptions including buffers. Coverage.csv counts source observations. Use [availability](availability.csv) or [model counts](../results/tables/eligible_counts.csv) for eligible data. The first and last clocks in the session metadata describe observed starts before the additional exclusions.

The latest preparation agrees with the open upstream data on all 11 participant profiles and 88 session dates. Signal values follow the revised manuscript workflow.

The optional Tier 1 audit lists 89 unresolved fields, including 88 actual end times and one manuscript DOI. See [scope](../protocol/applicability.md).
