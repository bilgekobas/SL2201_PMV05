import itertools
import os
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, false_discovery_control, norm, t

out = Path(__file__).resolve().parent
root = Path(os.environ["PMV_LOCAL_ROOT"])
sys.path.insert(0, str(out.parents[1] / "reproduction/Codes"))
rev = import_module("04_Mixed_Effects_Analysis")
s = ["T1", "T2", "T3", "T4"]
ids = ["part_id", "scenario"]
key = ids + ["unix"]
a = pd.read_csv(
    root / "Git/01 Data/00_SL2201_CombinedData.csv", low_memory=False
).rename(columns={"part-id": "part_id"})
a = a[(a["lab-id"] == "SL") & (a["break"] != 1)].copy()
a["bin"] = pd.to_datetime(a.datetime, format="mixed").dt.floor("5min")
q = pd.read_csv(out / "rmssd120_original_rules.csv")
m = (
    q[key + ["rmssd", "pass_qc"]]
    .rename(columns={"rmssd": "new"})
    .merge(a, on=key, validate="one_to_many")
)
assert len(m) == 464 and not m.duplicated(key).any()


def bins(df):
    return df.groupby(ids + ["bin"], as_index=False)[
        ["lf/hf", "rmssd", "EDA_Tonic", "skin-temp-wrist-smooth"]
        + (["new"] if "new" in df else [])
    ].mean()


def trim(df, col):
    for c in ["lf/hf", col, "EDA_Tonic", "skin-temp-wrist-smooth"]:
        g = df.groupby(ids)[c]
        l, h = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
        df = df[df[c].between(l - 1.5 * (h - l), h + 1.5 * (h - l))]
    return df


# Profile REML via sufficient statistics for each participant x scenario cell.
def fit(d, col, intercept=False):
    z = d.groupby(ids)[col].agg(["mean", "count", "var"]).reset_index()
    y = z["mean"].to_numpy()
    mu = y.mean()
    scale = y.std()
    y = (y - mu) / scale
    ss = (z["var"].fillna(0) * (z["count"] - 1)).sum() / scale**2
    x = np.eye(4)[z.scenario.map(s.index)]
    n = len(d)
    N = len(z)
    same = np.equal.outer(z.part_id.to_numpy(), z.part_id.to_numpy())
    diag = np.diag(1 / z["count"])
    pos = np.tril_indices(4)

    def f(v, ret=False):
        L = np.zeros((4, 4))
        if intercept:
            L[:, 0] = v[0]
        else:
            L[pos] = v
        G = L @ L.T
        V = diag + same * (x @ G @ x.T)
        W = np.linalg.inv(V)
        I = x.T @ W @ x
        C = np.linalg.inv(I)
        b = C @ x.T @ W @ y
        r = W @ (y - x @ b)
        var = (ss + y @ r) / (n - 4)
        obj = (n - 4) * np.log(var) + np.linalg.slogdet(I)[1] + np.linalg.slogdet(V)[1]
        if ret:
            return (
                b * scale + mu,
                C * var * scale**2,
                np.linalg.eigvalsh(G) * var * scale**2,
            )
        P = W - W @ x @ C @ x.T @ W
        grad = 2 * x.T @ (same * (P - np.outer(r, r) / var)) @ x @ L
        return obj, np.array([grad[:, 0].sum()]) if intercept else grad[pos]

    fits = [
        minimize(
            f,
            [k] if intercept else (np.eye(4) * k)[pos],
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 2000},
        )
        for k in [0.1, 1, 3]
    ]
    best = min(fits, key=lambda v: v.fun)
    assert best.success or np.max(abs(best.jac)) < 1e-4
    b, C, e = f(best.x, True)
    print("fit", n, N, b.round(3), e.round(4), np.ptp([r.fun for r in fits]).round(5))
    return b, C, e


rows = []
means = []


def report(label, b, C, ref, n, e, ratio=False):
    transform = np.exp if ratio else lambda a: a
    D = np.eye(4)[1:] - np.eye(4)[0]
    pglobal = chi2.sf((D @ b) @ np.linalg.solve(D @ C @ D.T, D @ b), 3)
    means.append(
        dict(
            model=label,
            n=n,
            **dict(zip(s, transform(b))),
            wald_p=pglobal,
            variance_info=str(e),
        )
    )
    tmp = []
    for i, j in itertools.combinations(range(4), 2):
        w = np.eye(4)[i] - np.eye(4)[j]
        val = w @ b
        se = np.sqrt(w @ C @ w)
        h = ref.ppf(0.975) * se
        tmp.append(
            dict(
                model=label,
                contrast=s[i] + " - " + s[j],
                estimate=transform(val),
                lo=transform(val - h),
                hi=transform(val + h),
                p=2 * ref.sf(abs(val / se)),
            )
        )
    pv = np.array([r["p"] for r in tmp])
    ix = pv.argsort()
    for r, adj in zip(tmp, false_discovery_control(pv)):
        r["q"] = adj
    for i, p in zip(
        ix, np.minimum(1, np.maximum.accumulate(pv[ix] * np.arange(6, 0, -1)))
    ):
        tmp[i]["holm6"] = p
    rows.extend(tmp)
    print(
        label, [(round(float(r["estimate"]), 2), round(float(r["q"]), 4)) for r in tmp]
    )


full = trim(bins(a), "rmssd")
new = trim(bins(m), "new")
for name, df, col in [
    ("original", full, "rmssd"),
    ("matched_old", new, "rmssd"),
    ("120s", new, "new"),
    ("120s_no_retrim", bins(m), "new"),
    ("120s_5s_gap", trim(bins(m[m.pass_qc]), "new"), "new"),
]:
    for simple in (False, True):
        b, C, e = fit(df, col, simple)
        report(
            name + ("_RI" if simple else ""),
            b,
            C,
            t(10) if simple else norm,
            len(df),
            e,
        )
pd.DataFrame(rows).to_csv(out / "model_contrasts.csv", index=False)
pd.DataFrame(means).to_csv(out / "model_means.csv", index=False)
saved = pd.read_csv(
    root / "01_Model_Outputs_Baseline/00_Contrasts_analysis_output_rmssd.csv"
)
assert np.max(abs(saved.estimate - pd.DataFrame(rows).estimate.iloc[:6])) < 0.001
print("bins", new.groupby("scenario").size())
rev.paired.DATA = out.parent / "work"
v = pd.read_csv(
    rev.paired.DATA / "SET_timeseries_with_SET.csv", low_memory=False
).rename(columns={"part-id": "part_id"})
v = v[(v["lab-id"] == "SL") & (v.location == "Lab") & (v["break"] != 1)]
vi = v[ids + ["date"]].drop_duplicates().copy()
assert len(vi) == 44
vi["order"] = pd.to_datetime(vi.date, format="%d-%m-%y").groupby(vi.part_id).rank()
vi["visit"] = np.arange(44)
u = q[key + ["rmssd"]].rename(columns={"rmssd": "new"}).merge(v, on=key)
print("matched", len(u), u.groupby(["scenario", "cluster"]).size())
assert not u.duplicated(key).any()
for name, df, col in [
    ("session_old", v, "rmssd"),
    ("session_matched", u, "rmssd"),
    ("session_new", u, "new"),
]:
    g = df.groupby(ids + ["cluster"])[col].median().reset_index().merge(vi, on=ids)
    x = np.array(
        [
            rev.row(sc, int(period == "Afternoon"), order, True)
            for sc, period, order in zip(g.scenario, g.cluster, g.order)
        ]
    )
    assert np.linalg.matrix_rank(x) == 11
    b, C, e = rev.gaussian(
        x, np.log(g[col].to_numpy()), g.part_id.to_numpy(), g.visit.to_numpy()
    )
    H = np.array(
        [
            np.mean(
                [rev.row(sc, h, k, True) for k in range(1, 5) for h in range(2)], axis=0
            )
            for sc in s
        ]
    )
    report(name, H @ b, H @ C @ H.T, t(g.part_id.nunique() - 1), len(g), e, True)
    print(len(g), e)
pd.DataFrame(rows).to_csv(out / "model_contrasts.csv", index=False)
pd.DataFrame(means).to_csv(out / "model_means.csv", index=False)
# Exact paired sensitivity check with one mean per participant and scenario.
piv = new.pivot_table(index="part_id", columns="scenario", values="new")
piv.to_csv(out / "participant_means.csv")
pairs = []
for i, j in itertools.combinations(s, 2):
    y = (piv[i] - piv[j]).dropna().to_numpy()
    null = np.array(list(itertools.product([-1, 1], repeat=len(y)))) @ y
    pairs.append(
        [i + " - " + j, len(y), y.mean(), np.mean(abs(null) >= abs(y.sum()) - 1e-8)]
    )
tab = pd.DataFrame(
    pairs, columns=["contrast", "participants", "difference_ms", "exact_p"]
)
tab["q"] = false_discovery_control(tab.exact_p)
tab.to_csv(out / "paired_check.csv", index=False)
print(tab)
