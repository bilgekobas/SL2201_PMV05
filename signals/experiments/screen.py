from pathlib import Path

import pandas as pd

out = Path(__file__).parent
a = pd.read_csv(out / "candidates.csv")
a["original_pass"] = a.rmssd.notna()
a["device_support"] = (a.device_cov >= 0.8) & (a.device_pairs >= 100)
a["hr_difference"] = (a.adaptive_hr - a.device_hr).abs()
a["rmssd_difference"] = a.adaptive_rmssd - a.device_rmssd
a["supported"] = a.device_support & (a.hr_difference <= 5) & (a.adaptive_gap <= 10)
a["tier"] = "excluded"
for c in [0.75, 0.8, 0.85, 0.9]:
    k = (a.adaptive_cov >= c) & a.supported & a.adaptive_rmssd.notna()
    a.loc[k, "tier"] = str(c)
    for name, m in [
        ("all", k),
        ("new", k & ~a.original_pass),
        ("lost", a.original_pass & ~k),
    ]:
        g = a[m]
        print(
            c,
            name,
            len(g),
            g["session-id"].nunique(),
            g.part_id.nunique(),
            g.adaptive_lf_hf.count(),
            g.rmssd_difference.abs().quantile([0.5, 0.9]).round(2).tolist(),
            g.rmssd_difference.max(),
        )
print("baseline supported")
m = (
    a.original_pass
    & a.device_support
    & ((a.base_hr - a.device_hr).abs() <= 5)
    & (a.base_gap <= 10)
)
print(m.sum(), (a.base_rmssd - a.device_rmssd)[m].abs().quantile([0.5, 0.9]))
print(a.groupby("tier").scenario.value_counts())
a.to_csv(out / "screening.csv", index=False)
print(a[a.tier != "excluded"].duplicated(["session-id", "unix"]).sum())
for k in ["base", "merge", "adaptive"]:
    for c in [0.9, 0.85, 0.8]:
        m = (
            a.device_support
            & ((a[k + "_hr"] - a.device_hr).abs() <= 5)
            & (a[k + "_gap"] <= 10)
            & (a[k + "_cov"] >= c)
        )
        g = a[m]
        r = g[k + "_rmssd"]
        v = g.device_rmssd
        print(
            k,
            c,
            len(g),
            g["session-id"].nunique(),
            (r - v).abs().quantile([0.5, 0.9]).round(2).tolist(),
            ((r - v).abs() / v).quantile([0.5, 0.9]).round(2).tolist(),
            (r - v).median().round(2),
            r.corr(v).round(2),
        )
keep = a.tier.isin(["0.85", "0.9"])
q = a.loc[
    keep,
    [
        "session-id",
        "part_id",
        "scenario",
        "unix",
        "archive",
        "original_pass",
        "adaptive_cov",
        "adaptive_pairs",
        "adaptive_gap",
        "adaptive_hr",
        "adaptive_rmssd",
        "adaptive_sdnn",
        "adaptive_lf_hf",
        "device_cov",
        "device_hr",
        "device_rmssd",
        "rmssd_difference",
    ],
].copy()
q["legacy_rmssd"] = pd.read_csv(out / "legacy_reconstruction.csv").rmssd.loc[keep]
print(
    q.groupby("scenario").size(),
    q.legacy_rmssd.median(),
    q.adaptive_rmssd.median(),
    q.device_rmssd.median(),
    (q.legacy_rmssd - q.device_rmssd).abs().median(),
)
assert len(q) == 283 and not q.duplicated(["session-id", "unix"]).any()
q.to_csv(out / "adaptive85_exploratory.csv", index=False)
