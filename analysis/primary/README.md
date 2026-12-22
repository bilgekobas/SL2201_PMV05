# Primary sample and interruption rules

The current analysis uses centred five-minute means for wrist temperature, tonic EDA and device HR after the interruption exclusions. Each mean uses the current minute and up to two contiguous valid neighbours on each side. Session boundaries, excluded minutes and missing values stop the window. No values are imputed. Exposure variables, questionnaires and pulse variability retain their original resolution.

The [analysis file](../../data/analysis_minutes.csv) contains 14,579 minute starts across 88 sessions. This is a post hoc revision of the primary analysis. The [full grid](../../data/minutes.csv) preserves original measurements and timing. Select valid_session = 1 to reproduce the sample.

| Selection step | Removed at step | Remaining |
|---|---:|---:|
| Planned grid | 0 | 15,840 |
| No source observation, including 476 minutes in 75 bounded recorded breaks | 962 | 14,878 |
| One minute before and two after each recorded break | 225 | 14,653 |
| Nine accelerometer candidates | 47 | 14,606 |
| One minute before and two after each candidate | 27 | 14,579 |

[Breaks](breaks.csv) uses inclusive, zero-based minute offsets within exposure. R01–R75 denote log intervals bounded by observed minutes on both sides. U01–U09 are possible interruptions, six with stronger paired evidence and three meeting the broader rule. Neither leaving the room nor bathroom use was established. Lunch, setup and between-session periods do not enter the search. No HR-based exclusion was applied.

[Apply the ledger](../../scripts/apply_breaks.py) to the observed starts before summarising exposures and physiology. The [additional exclusions](../../qc/exclusions.csv) use an inclusive start and exclusive end in seconds. The rule applies to processed window starts. Longer pulse windows can extend beyond the start minute. No time compression or interpolation is performed.

[Re-detect the candidates](../check_movement.py) using the raw archives. Compute the vector magnitude of 32 Hz acceleration in g and the peak-to-peak range per second. Advance six-second windows in one-second steps. Require at least five seconds with range ≥0.30 g, ≥25% of spectral power at frequencies ≥0.5 Hz in the 1.4–2.3 Hz band, and normalized autocorrelation ≥0.30 at one or more lags of 14–23 samples. Merge overlapping or touching qualifying windows. The amplitude and frequency choices draw on [Straczkiewicz et al.](https://doi.org/10.1038/s41746-022-00745-z). This custom screen uses a Fourier spectrum and autocorrelation. Its accuracy for detecting departures is unknown.

Require at least three qualifying windows per bout and five in at least one of two bouts. Six candidates had at least five in both. The second bout starts at least 45 seconds after the first ends and within 15 minutes of its onset. Require complete acceleration and an average of ≥20 active seconds per minute across touched minutes. Exclude the first and last five nominal minutes, recorded breaks and their buffers, and require two observed minutes on each side. Resolve overlaps by the larger minimum window count, then the larger sum. Include every minute touched from first onset through the final bout, plus the buffers. The log check and the nine frozen intervals are documented in the supplement.
