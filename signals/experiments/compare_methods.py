from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).parent
a = pd.read_csv(out / "candidates.csv")
assert np.allclose(a.rmssd, a.base_rmssd.where(a.base_cov >= 0.9), equal_nan=True)
rows = []
for k in ["base", "merge", "adaptive", "device"]:
    for c in [0.9, 0.85, 0.8, 0.75]:
        r = a[k + "_rmssd"]
        m = (a[k + "_cov"] >= c) & r.notna() & (a[k + "_pairs"] >= 100)
        if k == "device":
            print(k, c, m.sum())
            continue
        hr = (a[k + "_hr"] - a.device_hr).abs()
        for name, ix in [("all", m), ("added", m & a.rmssd.isna())]:
            ref = ix & (a.device_cov >= 0.8) & (a.device_pairs >= 100)
            diff = (r - a.device_rmssd)[ref]
            rows.append(
                [
                    k,
                    c,
                    name,
                    ix.sum(),
                    a.loc[ix, "session-id"].nunique(),
                    a.loc[ix, "part_id"].nunique(),
                    (ix & a[k + "_lf_hf"].notna()).sum(),
                    ref.sum(),
                    diff.abs().median(),
                    diff.abs().quantile(0.9),
                    diff.median(),
                    hr[ix].median(),
                    (hr[ix] > 5).sum(),
                ]
            )
b = pd.DataFrame(
    rows,
    columns="method coverage subset n sessions participants spectral comparable median_abs_ms p90_abs_ms bias_ms hr_med_abs hr_over5".split(),
)
b.to_csv(out / "comparison.csv", index=False)
print(
    b[(b.subset == "added") | ((b.coverage == 0.9) & (b.method == "base"))]
    .round(2)
    .to_string(index=False)
)
