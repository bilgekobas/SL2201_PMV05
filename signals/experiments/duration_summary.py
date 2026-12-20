from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).parent
a = pd.read_csv(out / "duration_qc.csv")
keys = ["session-id", "unix"]
a = a.drop_duplicates(keys + ["seconds"]).copy()
assert len(a) == 14022 * 3
a["error"] = a.rmssd - a.device_rmssd
n = a.seconds
p = a[["pairs", "device_pairs"]].min(axis=1)
a["pass_qc"] = (
    (a.coverage >= 0.85)
    & (a.device_cov >= 0.8)
    & ((a.hr - a.device_hr).abs() <= 5)
    & (p >= n * 100 / 240)
    & (a.gap <= n / 24)
)
a["strict"] = a.pass_qc & (a.coverage >= 0.9) & (a.device_cov >= 0.9) & (p >= n * 2 / 3)
a["fixed100"] = a.pass_qc & (p >= 100)
a["fixed_gap"] = (
    (a.coverage >= 0.85)
    & (a.device_cov >= 0.8)
    & ((a.hr - a.device_hr).abs() <= 5)
    & (p >= n * 100 / 240)
    & (a.gap <= 10)
)
b = a[(n == 240) & a.pass_qc]
old = pd.read_csv(out / "adaptive85_exploratory.csv")
assert len(b) == len(old) == 283 and np.allclose(
    b.sort_values(keys).rmssd, old.sort_values(keys).adaptive_rmssd
)
a = a.merge(
    b[keys + ["rmssd"]].rename(columns={"rmssd": "reference240"}), on=keys, how="left"
)
a["delta"] = a.rmssd - a.reference240


def metrics(g):
    d = g.error.abs()
    x = g.delta.abs()
    return dict(
        rows=len(g),
        people=g.part_id.nunique(),
        sessions=g["session-id"].nunique(),
        complete=(g.groupby("part_id").scenario.nunique() == 4).sum(),
        median_abs=d.median(),
        p90_abs=d.quantile(0.9),
        bias=g.error.median(),
        r=g.rmssd.corr(g.device_rmssd),
        paired=x.count(),
        median_change=x.median(),
        p90_change=x.quantile(0.9),
        median_pairs=g.pairs.median(),
    )


rows = []
for rule in ["pass_qc", "strict", "fixed100", "fixed_gap"]:
    for sec, g in a[a[rule]].groupby("seconds"):
        for name, w in [
            ("all", g),
            *g.groupby("scenario"),
            ("new", g[g.reference240.isna()]),
        ]:
            if len(w):
                rows.append(dict(rule=rule, seconds=sec, scenario=name, **metrics(w)))
z = pd.DataFrame(rows)
z.to_csv(out / "duration_comparison.csv", index=False)
print(z[(z.rule == "pass_qc") | (z.scenario == "all")].round(2).to_string(index=False))
g = a[a.pass_qc].sort_values(["seconds", "part_id", "scenario", "unix"])
g.to_csv(out / "rmssd_retained.csv", index=False)
g.groupby(["seconds", "part_id", "scenario"]).size().unstack(fill_value=0).to_csv(
    out / "duration_participants.csv"
)
for sec, w in g.groupby("seconds"):
    print(
        sec,
        w.groupby("session-id")
        .unix.apply(lambda x: sec + x.diff().clip(upper=sec).sum())
        .sum()
        / 60,
        w.groupby("scenario").size().to_dict(),
    )
a["unchanged"] = a.fixed_gap & (a[["pairs", "device_pairs"]].min(axis=1) >= 100)
for name, mask in [
    ("unchanged", a.unchanged),
    ("scaled", a.pass_qc),
    ("fixedgap", a.fixed_gap),
]:
    for sec, w in a[mask].groupby("seconds"):
        w = w.sort_values(["session-id", "unix"])
        print(
            name,
            sec,
            w.groupby("scenario").size().to_dict(),
            w.groupby("session-id")
            .unix.apply(lambda x: sec + x.diff().clip(upper=sec).sum())
            .sum()
            / 60,
        )
        if name == "unchanged" and sec == 120:
            print(metrics(w), metrics(w[w.reference240.isna()]))
            print(w.groupby(["part_id", "scenario"]).size().unstack(fill_value=0))
            w.to_csv(out / "rmssd120_original_rules.csv", index=False)
            print(w.groupby("scenario").error.apply(lambda x: x.abs().median()))
            print(
                "matched",
                w[w.reference240.notna()].error.abs().median(),
                b.merge(w[keys], on=keys).error.abs().median(),
            )
            print(
                "participants",
                w.groupby("part_id").error.apply(lambda x: x.abs().median()).median(),
            )
print("fixed100 60", a[(a.seconds == 60) & a.unchanged].shape)
summary = []
for rule in ["unchanged", "fixed_gap", "pass_qc", "fixed100", "strict"]:
    for sec in [60, 120, 240]:
        w = a[a[rule] & (a.seconds == sec)].sort_values(["session-id", "unix"])
        for label, h in [("all", w), *w.groupby("scenario")]:
            mins = (
                sum(
                    sec + x.unix.diff().clip(upper=sec).sum()
                    for _, x in h.groupby("session-id")
                )
                / 60
            )
            summary.append(
                dict(
                    rule=rule,
                    seconds=sec,
                    scenario=label,
                    unique_minutes=mins,
                    **(metrics(h) if len(h) else dict(rows=0)),
                )
            )
pd.DataFrame(summary).to_csv(out / "duration_results.csv", index=False)
assert len(pd.read_csv(out / "rmssd120_original_rules.csv")) == 464
