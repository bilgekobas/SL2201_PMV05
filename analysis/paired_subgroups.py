from pathlib import Path

import numpy as np
import pandas as pd
from paper import load
from scipy.stats import t

d, _, _ = load()
dst = Path(__file__).parent.parent / "results"
dst.mkdir(exist_ok=True)
keys = [
    "pmv",
    "SET_C",
    "tdb",
    "top",
    "tsv",
    "tcv",
    "tpv",
    "skin-temp-wrist-smooth",
    "eda_tonic",
    "hr-clean",
]
assert len(d) == 88 and d[keys].count().tolist() == [88] * 4 + [83] * 3 + [88] * 3
main = pd.read_csv(dst / "session/all_contrasts.csv")
out = []
for k, label in zip(
    keys[-3:], ["Wrist skin temperature (°C)", "Tonic EDA", "Heart rate (bpm)"]
):
    w = d.pivot(index=["part-id", "sex", "cluster"], columns="scenario", values=k)
    log = k == "eda_tonic"
    if log:
        w = np.log(w)
    for a, b in ["21", "31", "41", "43", "42", "32"]:
        diff = w["T" + a] - w["T" + b]
        u = diff.groupby(level=["part-id", "sex"]).mean()
        for group, v in zip(
            ["All", "Women", "Men", "Morning", "Afternoon"],
            [
                u,
                u.xs("F", level="sex"),
                u.xs("M", level="sex"),
                diff.xs("Morning", level="cluster"),
                diff.xs("Afternoon", level="cluster"),
            ],
        ):
            n = len(v)
            assert n == v.count()
            lo, hi = t.interval(0.95, n - 1, loc=v.mean(), scale=v.sem())
            est = np.array([v.mean(), lo, hi])
            if log:
                est = np.exp(est)
            if group == "All":
                m = main[
                    (main.Outcome == label)
                    & (main.Comparison == "Scenario")
                    & (main.Contrast == "T" + a + " − T" + b)
                ].iloc[0]
                assert np.allclose(
                    est, m[["Estimate", "95% low", "95% high"]].astype(float)
                )
            out.append([label, "T" + a + " vs T" + b, group, n, *est])
r = pd.DataFrame(
    out, columns=["Outcome", "Pair", "Group", "n", "Estimate", "Lower", "Upper"]
)
r.to_csv(dst / "paired_subgroups.csv", index=False)
