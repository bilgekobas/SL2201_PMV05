# Reproduce the current analysis

Use Python 3.12 in a clean environment. Run from the repository root. The default verifies both Zenodo files against the hashes in [the input loader](../reproduction/run.py). For offline use place the files in the ignored reproduction/inputs directory. The combined CSV must match the published hash in either mode.

```sh
python -m pip install -r requirements.txt
python run_analysis.py
```

An explicit alternative, `python run_analysis.py --repository-votes`, uses the separately verified [repository workbook](../data/inputs/00_SL2201_SubjectiveResponses.xlsx). Its SHA-256 differs from the Zenodo workbook. With the verified combined CSV it regenerated the committed overview byte for byte before refitting. This checks the displayed data, without establishing workbook identity. Use one mode per run.

The [runner](../run_analysis.py) rebuilds session models and paired estimates before PMV subsets, 30- and 15-minute trajectories, sex and period models, Table 5, serial EDA and the overview. Refitting overwrites generated results. Numerical optimisers can vary slightly across platforms. The numbered modules under reproduction/Codes supply shared functions. Run the top-level entry point.

To regenerate the reusable data from a prepared run, execute the following commands. Structural checks are separate from the optional WWMW completeness audit.

```sh
python scripts/export.py
python verify.py --release
python scripts/check_release.py
```

## Source signals

The standard workflow uses tracked [processed inputs](../data/inputs). Row numbers in processed.csv index the combined source. In device_minutes.csv they index the break-filtered timeline. Device HR is the main HR endpoint. The hr_bpm column in processed.csv is the pulse reconstruction used for comparison. The shared physiology table uses hr_bpm for device HR.

Raw archives are restricted. With authorised ZIPs, use `python analysis/preprocess.py PATH_TO_ZIPS` before preparation and `python analysis/device_hr.py PATH_TO_ZIPS` after preparation. The optional `python analysis/ibi_check.py PATH_TO_ZIPS` rebuilds the IBI supplement. PNG rendering uses render6.py with Pillow and Arial. The normal workflow produces SVG figures.

- **skin_c** and **tonic_us** are medians over 60 s of 4 Hz wrist temperature (°C) and tonic conductance (µS). Screen temperature outside 25–40 °C and EDA outside 0.05–60 µS. Flag steps above 1 °C/s or 10 µS/s, missing samples and five seconds on either side. Filter each surviving run of at least 30 s separately using a second-order forward-backward Butterworth low-pass at 0.1 Hz for temperature and 0.05 Hz for tonic EDA. Require at least 216 of 240 samples and no gap over five seconds. temp_n and eda_n count usable samples. These are exploratory study-specific thresholds. The low-frequency EDA component is a tonic proxy. See [Kleckner et al.](https://doi.org/10.1109/TBME.2017.2758643) for related artifact-screening principles.
- **Pulse detection** uses 64 Hz BVP, third-order 0.5–5 Hz zero-phase filtering, adaptive prominence, quadratic peak timing and local pulse templates. Remove weak extra peaks when the two short intervals together match local timing. Require 333–1500 ms intervals, within 20% of the 11-interval local median and template correlations ≥0.8, or within 12% with correlations ≥0.65. No interpolation enters RMSSD.
- **hr_bpm** uses 60,000 divided by mean accepted interval in ms over 240 s. Require 70% temporal coverage and agreement within 5 bpm with the same device's mean HR. This is an internal check. No independent ECG was available.
- **rmssd_ms** uses 120 s, ≥85% accepted pulse duration, ≥80% device interval duration, the same HR check, ≥100 adjacent interval pairs in both streams and no gap over 10 s. Compute successive differences only across consecutive accepted intervals. Device IBI continuity uses 2 ms tolerance. **lf_hf** uses 240 s, the same thresholds and a five-second gap limit. Interpolate at 4 Hz, apply Welch with 128 s segments, linear detrending and 50% overlap, then integrate 0.04–0.15 and 0.15–0.40 Hz.
- Suffixes 60, 120 and 240 indicate seconds. coverage and device_coverage are fractions, pairs is the smaller adjacent-pair count, and gap is the longest time between valid interval endpoints including boundaries in seconds. sensitivity columns contain RMSSD in ms with scaled pair minima 25/50/100 and gap limits 2.5/5/10 s. Do not pool durations.
