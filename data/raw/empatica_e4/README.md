# Empatica E4 visit archives

This folder is public. The [manifest](manifest.csv) contains one row per inventoried ZIP. The [Zenodo v3 release](https://doi.org/10.5281/zenodo.16906420) covers processed files. It does not include these archives. Confirm the scope of raw-data sharing before uploading. Keep unreviewed originals and device assignment keys in private storage.

The existing preprocessing scripts expect one ZIP per visit day with both periods. There were 44 visits and 88 exposure sessions. Use neutral filenames such as `SL2201_E4_001.zip`. Retain the original channel names at the archive root.

| Files | Use |
|---|---|
| BVP.csv, HR.csv, IBI.csv | Pulse waveform, device HR and beat intervals |
| EDA.csv, TEMP.csv | Skin conductance and wrist temperature |
| ACC.csv, tags.csv, info.txt | Optional motion, events and documentation |

Review internal filenames, timestamps, tags, notes, identifiers and ZIP metadata. Renaming a file does not anonymise its contents. Avoid publishing names, device serials or participant keys. The time-alignment code depends on original timestamps. Keep incompatible or unapproved recordings outside this public folder.

Run `python scripts/inventory_e4.py` from the repository root after adding reviewed files. It checks channel names, BVP rate, archive integrity and unique visit days, then updates checksums and the source count. It cannot verify consent, unit identity or channel quality. Confirm completeness against all visits before [reprocessing](../../../analysis/README.md). Never infer consistent device allocation from a date match.
