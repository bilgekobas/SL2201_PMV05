import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, false_discovery_control, norm, t

s = ["T1", "T2", "T3", "T4"]
ids = ["part_id", "scenario"]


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


def run_models(frames, out):
    rows.clear()
    means.clear()
    frame = frames.rename(columns={"part-id": "part_id"}).copy()
    frame["bin"] = frame.unix // 300
    for k in ["skin-temp-wrist-smooth", "eda_tonic", "hr-clean", "rmssd", "lf/hf"]:
        g = frame.dropna(subset=[k])
        if k != "hr-clean":
            g = g.groupby(ids + ["bin"], as_index=False)[k].mean()
        group = g.groupby(ids)[k]
        lo, hi = group.transform("quantile", 0.25), group.transform("quantile", 0.75)
        g = g[g[k].between(lo - 1.5 * (hi - lo), hi + 1.5 * (hi - lo))]
        for simple in (False, True):
            b, C, e = fit(g, k, simple)
            report(
                k + ("_RI" if simple else ""),
                b,
                C,
                t(g.part_id.nunique() - 1) if simple else norm,
                len(g),
                e,
            )
    pd.DataFrame(rows).to_csv(out / "legacy_contrasts.csv", index=False)
    pd.DataFrame(means).to_csv(out / "legacy_means.csv", index=False)
