"""Aggregate authorized E4 exports without publishing raw streams or timestamps."""

import sys
import zipfile
from pathlib import Path

import analysis as a
import numpy as np
import pandas as pd

dst = a.here.parent / "data/inputs"
dst.mkdir(exist_ok=True)
raw = pd.read_csv(a.data / "SET_timeseries_with_SET.csv", low_memory=False)
files = {}
for f in Path(sys.argv[1]).rglob("*.zip"):
    with zipfile.ZipFile(f) as z, z.open("BVP.csv") as h:
        day = int(float(h.readline())) // 86400
        assert day not in files
        files[day] = f
rows = []
for day, group in raw.groupby(raw.unix // 86400):
    with zipfile.ZipFile(files[day]) as z, z.open("HR.csv") as h:
        origin = float(h.readline())
        assert float(h.readline()) == 1
        hr = np.fromstring(h.read(), sep="\n")
    for i, t in group.unix.items():
        start = int(np.ceil(t - origin))
        x = hr[start : start + 60] if start >= 0 else np.array([])
        keep = x[np.isfinite(x) & (x >= 40) & (x <= 200)]
        rows.append((i, len(keep), np.median(keep) if len(keep) >= 54 else np.nan))
tab = pd.DataFrame(rows, columns=["row", "seconds", "device_bpm"]).sort_values("row")
assert np.array_equal(tab.row, raw.index)
tab.to_csv(dst / "device_minutes.csv", index=False, float_format="%.8g")
print(tab.describe())
