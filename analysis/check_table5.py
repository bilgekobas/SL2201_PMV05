"""Independent participant summaries and regression checks for Table 5."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, load, phys
from scipy.stats import chi2, t

root = Path(__file__).parent.parent / "results"
b = pd.read_csv(root / "table5.csv")
stats = pd.read_csv(root / "table5_fits.csv")
joint = pd.read_csv(root / "period/block.csv")
assert len(b) == 21 and len(stats) == 27 and not b.duplicated(["term", "outcome"]).any()
np.testing.assert_allclose(b.p, chi2.sf(b.LR, b.df))
np.testing.assert_allclose(b.f**2 * (1 - b.R2_full), b.delta)
np.testing.assert_allclose(b.R2_full - b.R2_reduced, b.delta)
np.testing.assert_allclose(b.iloc[::7].R2_full, stats.iloc[::9].R2m)
np.testing.assert_allclose(b.iloc[6::7].LR, joint.iloc[:3].three_way_LR, atol=1e-5)
np.testing.assert_allclose(
    b.iloc[6::7].LR.to_numpy() + b.iloc[5::7].LR.to_numpy(),
    joint.iloc[:3].LR,
    atol=1e-5,
)
bs = b.sort_values("p")
np.testing.assert_allclose(
    bs.holm,
    np.minimum(1, np.maximum.accumulate(bs.p.to_numpy() * np.arange(21, 0, -1))),
)
d, _, _ = load()
signs = np.array(list(product([-1, 1], repeat=11)))
rows = []
for k in list(phys)[:3]:
    w = d.assign(y=a.m.response_transform(k, d[k].to_numpy())).pivot(
        index=["part-id", "scenario"], columns="cluster", values="y"
    )
    u = (w.Afternoon - w.Morning).groupby(level=0).mean().to_numpy()
    p = (np.abs(signs @ u) >= abs(u.sum()) - 1e-10).mean()
    width = t.ppf(0.975, 10) * u.std(ddof=1) / np.sqrt(11)
    vals = np.array([u.mean(), u.mean() - width, u.mean() + width])
    rows.append([phys[k], *(np.exp(vals) if k == "eda_tonic" else vals), p])
r = pd.DataFrame(rows, columns=["outcome", "estimate", "low", "high", "p"])
r["holm"] = a.paired.holm(r.p)
r.to_csv(root / "period_check.csv", index=False)
print(r.round(5).to_string(index=False))
