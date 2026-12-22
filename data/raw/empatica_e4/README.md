# Empatica E4 visit archives

This release contains 44 SenseLab Munich visits for SL2201 (PMV +0.50). Each ZIP covers one visit day with morning and afternoon exposure sessions. The archives are numbered chronologically from `SL2201_E4_001.zip` to `SL2201_E4_044.zip`. The number identifies a recording, not a participant. Only the 44 dates in [sessions.csv](../../../metadata/sessions.csv) are included. Aachen recordings are excluded.

The [manifest](manifest.csv) lists archive sizes, SHA-256 checksums and filenames. The ZIP containers were rebuilt with neutral metadata. All eight internal files per visit retain their original bytes, including Unix timestamps and event tags. Match the first BVP timestamp to the visit date and use Europe/Berlin for local session times. A file can include setup, breaks and other intervals outside the analysis windows. See the [preprocessing instructions](../../../analysis/README.md) for screening and alignment.

| Files | Use |
|---|---|
| BVP.csv, HR.csv, IBI.csv | Pulse waveform, device HR and beat intervals |
| EDA.csv, TEMP.csv | Skin conductance and wrist temperature |
| ACC.csv, tags.csv, info.txt | Optional motion, events and documentation |

The study lead confirmed public release of these 44 recordings with timestamps. The recordings remain pseudonymous. No device assignment keys are provided. See [ethics and access](../../../ethics/README.md). [Zenodo v4](https://doi.org/10.5281/zenodo.25508631) preserves all 44 visit ZIPs in `SL2201_v4_raw_Empatica_E4.zip` and provides their SHA-256 manifest. The raw and processed data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Run `python scripts/inventory_e4.py` from the repository root to regenerate the inventory. The script checks filenames, archive integrity, required channel names, BVP sample rate and unique study days. These checks do not establish channel quality or device allocation.
