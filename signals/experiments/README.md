# Earlier sensitivity analyses

These scripts preserve the earlier detector evaluation on the 14,027-row filtered sample. Use the parent directory for the final analysis. The initial evaluation included the Aachen archives for coverage only. No raw files or private row-level intermediate files are distributed here.

To reproduce the historical checks, complete the parent prepare stage and set PMV_LOCAL_ROOT to the study directory containing 00_Backup/02 Data, Data, Git/01 Data and 01_Model_Outputs_Baseline. The scripts need the local participant/session mapping in 00_PMV05Dataset.csv, the HeartPy240s export, the filtered and original combined files, raw ZIP archives and the original RMSSD contrast table. Run scripts in this order using Python 3.12.

1. process.py, join.py and validate.py create the first strict four-minute estimates and device checks.
2. audit.py reconstructs archived cardiac measures by averaging the available 240-second HeartPy outputs starting within each clock minute. All 14,027 values matched for each of HR, RMSSD and LF/HF. The upstream HeartPy peak detection script was unavailable.
3. alternatives.py, compare_methods.py and screen.py evaluate weak-peak merging and adaptive morphology thresholds. comparison.csv precedes the additional device and gap checks.
4. durations.py and duration_summary.py compare forward windows. duration_results.csv reports 14,022 unique starts after removing five repeated keys. The unchanged rule required 100 valid pairs and at most ten seconds of missing time in a gap. It retained 464 two-minute starts and no one-minute starts. The scaled rule in pass_qc rescales counts and gaps by duration.
5. models.py reconstructs the original scenario baseline, matched old measurements and 120 s sensitivity, paired checks and session comparisons. Model estimates are differences in ms except for session ratios. Earlier q and Holm columns adjust within RMSSD only. The final session analysis adjusts over the full physiology family.

Generated intermediate files can include restricted archive names. Keep them local. Only the aggregate comparisons and fitted summaries listed here are tracked.
