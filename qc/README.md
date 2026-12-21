# Release checks

The structural validation and [study checks](../scripts/check_release.py) cover 11 participant codes, 44 visits, 88 exposure sessions, 15,840 grid rows and 14,878 eligible timestamps. Of these, 14,875 have device HR. There are 83 endpoint questionnaires, including 48 with in-window timestamps. The [deviation log](deviations.csv) records exceptions.

During migration the verified combined CSV and the repository questionnaire workbook reproduced the original interactive page byte for byte with the tracked model tables. A separate refit using these inputs passed the PMV band, trajectory, sex, Table 5 and serial EDA checks. We retained the original manuscript outputs. The largest absolute change in a session model estimate was 0.000032 and in a PMV subset estimate was 0.000048, rounded up. No checked nominal or Holm p-value switched sides of 0.05 in the session, PMV subset, 15- and 30-minute trajectory, Table 5, serial EDA or sex contrast tables. This comparison excludes raw-signal processing and the raw IBI supplement.

The latest preparation agrees with the open upstream data on all 11 participant profiles and 88 session dates. Signal values follow the revised manuscript workflow.

The optional Tier 1 audit lists 89 unresolved fields, including 88 actual end times and one manuscript DOI. See [scope](../protocol/applicability.md).
