import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
raw = Path(os.environ["PMV_LOCAL_ROOT"]) / "00_Backup/02 Data/02 Biosignal"
a = pd.read_csv(out / "00_Filtered_combined_reprocessed.csv", low_memory=False)
for f in raw.rglob("*.zip"):
    g = a[a.archive == f.name]
    if g.empty:
        continue
    with zipfile.ZipFile(f) as z:
        with z.open("IBI.csv") as h:
            start = float(h.readline().split(b",")[0])
            x = np.loadtxt(h, delimiter=",", ndmin=2)
    if not len(x):
        continue
    t = x[:, 0] + start
    sums = np.r_[0, x[:, 1].cumsum()]
    a.loc[g.index, "device_ibi_fraction"] = (
        sums[t.searchsorted(g.unix + 240)] - sums[t.searchsorted(g.unix)]
    ) / 240
a["abs_diff_bpm"] = (a.hr_clean - a.device_hr).abs()
a[
    [
        "session-id",
        "unix",
        "archive",
        "coverage",
        "device_ibi_fraction",
        "hr_clean",
        "device_hr",
        "abs_diff_bpm",
        "qc",
    ]
].to_csv(out / "validation.csv", index=False)
print(a.groupby("qc").device_ibi_fraction.describe(), a.device_ibi_fraction.describe())
print(
    a.groupby("session-id")[["hr_clean", "rmssd", "lf_hf"]].count().gt(0).sum(),
    (a.abs_diff_bpm > 10).sum(),
    a.loc[a.abs_diff_bpm > 10, ["hr_clean", "device_hr", "rmssd"]].head(12),
)
assert np.allclose(a.hr_clean, 60000 / a.ibi, equal_nan=True) and np.allclose(
    a.lf_hf, a.lf / a.hf, equal_nan=True
)
a.loc[
    a.abs_diff_bpm > 10,
    ["session-id", "unix", "hr_clean", "device_hr", "abs_diff_bpm", "rmssd", "qc"],
].to_csv(out / "review.csv", index=False)
