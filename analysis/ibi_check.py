import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, key, load

dst = Path(__file__).parent.parent / "results"
dst.mkdir(exist_ok=True)
d, q, fr = load()
files = {}
for f in Path(sys.argv[1]).rglob("*.zip"):
    with zipfile.ZipFile(f) as z, z.open("BVP.csv") as h:
        day = int(float(h.readline())) // 86400
        assert day not in files
        files[day] = f
rows = []
for day, group in fr.groupby(fr.unix // 86400):
    with zipfile.ZipFile(files[day]) as z:
        with z.open("IBI.csv") as h:
            origin = float(h.readline().split(b",")[0])
            raw = np.loadtxt(h, delimiter=",", ndmin=2)
        with z.open("HR.csv") as h:
            hs = float(h.readline())
            assert float(h.readline()) == 1
            hr = np.fromstring(h.read(), sep="\n")
    et = origin + raw[:, 0]
    ev = raw[:, 1] * 1000
    assert np.all(np.diff(et) > 0)
    for idx, s in group.unix.items():
        i, j = et.searchsorted([s, s + 120])
        e, v = et[i:j], ev[i:j]
        valid = (e - v / 1000 >= s) & (v >= 333) & (v <= 1500)
        adj = valid[1:] & valid[:-1] & (abs(np.diff(e) * 1000 - v[1:]) < 2)
        use = v[valid]
        cov = use.sum() / 120000
        gap = np.diff(np.r_[0, e[valid] - s, 120]).max()
        ref = hr[max(0, int(s - hs)) : max(0, int(s + 120 - hs))]
        ok = (
            len(ref) == 120
            and len(use) > 0
            and abs(ref.mean() - 60000 / use.mean()) <= 5
        )
        rms = (
            np.sqrt(np.mean(np.diff(v)[adj] ** 2))
            if ok and gap <= 10 and adj.sum() >= 100
            else np.nan
        )
        rows.append(
            [idx, cov, rms if cov >= 0.85 else np.nan, rms if cov >= 0.80 else np.nan]
        )
w = fr.join(
    pd.DataFrame(rows, columns=["idx", "cov", "ibi85", "ibi80"]).set_index("idx")
)
assert len(w) == 14579
methods = ["rmssd", "ibi85", "ibi80"]
shared = w.rmssd.notna() & w.ibi85.notna()
w["bvp_matched"] = w.rmssd.where(shared)
w["ibi_matched"] = w.ibi85.where(shared)
methods += ["bvp_matched", "ibi_matched"]
overview = []
cnt = w.groupby(key)[methods].count()
med = w.groupby(key)[methods].median()
print(
    "any",
    cnt.gt(0).sum(),
    "5+",
    cnt.ge(5).sum(),
    "median",
    cnt.replace(0, np.nan).median(),
)
print(
    "starts",
    w[methods].count(),
    "device coverage quantiles",
    w["cov"].quantile([0.25, 0.5, 0.75]),
)


def unique_sec(g):
    return 120 + np.minimum(np.diff(np.sort(g.unix)), 120).sum()


cover = []
runs = []
match = []
for k in methods:
    good = w[w[k].notna()]
    sec = good.groupby(key).apply(unique_sec)
    overview.append(
        [
            k,
            len(good),
            len(sec),
            int((cnt[k] >= 5).sum()),
            sec.median() / 60,
            (sec >= 1800).sum(),
        ]
    )
    print(k, "median unique min", sec.median() / 60, "30+ min", (sec >= 1800).sum())
    for sc in a.paired.CONDITIONS:
        y = med[k].unstack(["scenario", "cluster"])[sc]
        u = cnt.xs(sc, level="scenario")[k]
        cover.append(
            [k, sc, u.sum(), (u > 0).sum(), (u >= 5).sum(), y.dropna().shape[0]]
        )
    for minimum in [1, 5]:
        x = (
            d.drop(columns="rmssd")
            .join(med[k].where(cnt[k] >= minimum).rename("rmssd"), on=key)
            .dropna(subset="rmssd")
        )
        design = np.array(
            [
                a.mixed.row(s, h == "Afternoon", o, True)
                for s, h, o in zip(x.scenario, x.cluster, x.order)
            ]
        )
        if np.linalg.matrix_rank(design) < design.shape[1]:
            continue
        b, c, _ = a.mixed.gaussian(
            design,
            np.log(x.rmssd.to_numpy()),
            x["part-id"].to_numpy(),
            x.visit.to_numpy(),
        )
        for kind, label, weight in a.mixed.contrasts(True):
            if kind not in ["Scenario", "Time within scenario"]:
                continue
            v = a.m.effect(
                (b, c), weight, np.exp, a.mixed.t.ppf(0.975, x["part-id"].nunique() - 1)
            )
            runs.append([k, minimum, len(x), kind, label, *v])
    if k not in ["ibi85", "ibi80"]:
        continue
    for what, m in [("window", w), ("session", med)]:
        z = m[["rmssd", k]].dropna()
        match.append(
            [
                k,
                what,
                len(z),
                z[k].median(),
                z.rmssd.median(),
                (z[k] - z.rmssd).median(),
                (z[k] - z.rmssd).abs().median(),
                z.corr(method="spearman").iloc[0, 1],
            ]
        )
    if k == "ibi85":
        print(
            "new windows",
            ((w.rmssd.isna()) & w[k].notna()).sum(),
            "new sessions",
            ((med.rmssd.isna()) & med[k].notna()).sum(),
            "lost sessions",
            ((med.rmssd.notna()) & med[k].isna()).sum(),
        )
for name, data, cols in [
    ("ibi_coverage", cover, "method scenario starts sessions five_plus paired_periods"),
    (
        "ibi_overlap",
        match,
        "method level n median_device median_detector median_difference median_absolute_difference spearman",
    ),
    ("ibi_refits", runs, "method minimum sessions comparison contrast ratio low high"),
]:
    r = pd.DataFrame(data, columns=cols.split())
    r.to_csv(dst / (name + ".csv"), index=False)
    if name == "ibi_refits":
        r = r[r.contrast.isin(["T4 − T2", "T4 − T1", "T4", "T2"])]
    print(r.round(3).to_string(index=False))


pd.DataFrame(
    overview,
    columns="method starts sessions five_plus median_window_span_minutes sessions_with_30min".split(),
).to_csv(dst / "ibi_summary.csv", index=False)
