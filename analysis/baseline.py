"""Early-level sensitivity. Run with and without --common, and with --continuous or --raw."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import t, chi2

out = Path(__file__).resolve().parents[1] / "results" / "baseline"
out.mkdir(exist_ok=True)
from paper import a, load, key

d, _, fr = load()
assert len(fr) == 14579 and len(d) == 88


def ml(X, y, p, v):
    P = np.equal.outer(p, p)
    V = np.equal.outer(v, v)
    n = len(p)

    def profile(z, coefs=False):
        f = cho_factor(np.eye(n) + P * z[0] + V * z[1])
        W = cho_solve(f, X)
        b = np.linalg.solve(X.T @ W, W.T @ y)
        if coefs:
            return b
        r = y - X @ b
        return (
            n * np.log(r @ cho_solve(f, r) / n)
            + 2 * np.log(np.diag(f[0])).sum()
            + n * (1 + np.log(2 * np.pi))
        )

    fits = [
        minimize(profile, seed, method="L-BFGS-B", bounds=[(0, 1e4)] * 2)
        for seed in [[0, 0], [1, 1], [10, 0.1]]
    ]
    vals = sorted(f.fun for f in fits if f.success)
    assert len(vals) > 0
    best = min((f for f in fits if f.success), key=lambda f: f.fun)
    return vals[0], profile(best.x, True)


common = "--common" in sys.argv
continuous = "--continuous" in sys.argv
raw = "--raw" in sys.argv
prefix = "common_" if common else "continuous_" if continuous else "raw_" if raw else ""
frames = {
    i: load(smoothed=not raw, split=None if continuous else i)[2] for i in [10, 20, 30]
}
cv = []
records = []
candidates = []
for k, label in [
    ("skin-temp-wrist-smooth", "Wrist"),
    ("eda_tonic", "EDA"),
    ("device", "HR"),
]:

    def window(i, j):
        return (
            fr[fr["time-elapsed"].between(i, j)]
            .groupby(key)[k]
            .agg(["median", "count"])
        )

    tx = np.log if label == "EDA" else np.asarray
    inv = np.exp if label == "EDA" else float
    for start, cut, end, minimum in [
        (2, 10, 178, 3),
        (2, 20, 178, 3),
        (0, 10, 179, 4),
        (0, 20, 179, 7),
        (0, 30, 179, 10),
    ]:
        fr = frames[cut]
        base = window(start, cut - 1)
        if common and start != 2:
            continue
        if common:
            early10 = window(2, 9)
            base = base.reindex(early10.index[early10["count"] >= 3])
        if common:
            fr = frames[20]
        later = window(20 if common else cut, end)
        u = (
            d.join(
                base["median"].where(base["count"] >= minimum).rename("early"), on=key
            )
            .join(later["median"].rename("later"), on=key)
            .dropna(subset=["early", "later"])
        )
        for matched in [False, True] if start == 2 and not common else [False]:
            z = (
                u
                if not matched
                else u[u.visit.isin(u.visit.value_counts().loc[lambda r: r == 2].index)]
            )
            p = z["part-id"].to_numpy()
            v = z.visit.to_numpy()
            n = len(z)
            assert z["part-id"].nunique() == 11
            sc = pd.get_dummies(z.scenario, dtype=float).to_numpy()[:, 1:] - 0.25
            h = z.cluster.eq("Afternoon").to_numpy(float) - 0.5
            m = z.sex.eq("M").to_numpy(float) - 0.5
            ctrl = np.column_stack(
                [np.ones(n), sc, pd.get_dummies(z.order, drop_first=True, dtype=float)]
            )
            early = tx(z.early.to_numpy())
            later_y = tx(z.later.to_numpy())
            for mode in ["unadjusted", "adjusted", "change"]:
                X = np.c_[ctrl, early - early.mean()] if mode == "adjusted" else ctrl
                y = later_y - early if mode == "change" else later_y
                # Equal-weight average across configurations, and across the other factor.
                full = np.column_stack(
                    [
                        X,
                        sc * h[:, None],
                        sc * m[:, None],
                        sc * (m * h)[:, None],
                        h,
                        m,
                        m * h,
                    ]
                )
                assert np.linalg.matrix_rank(full) == full.shape[1]
                b, c, sd = a.mixed.gaussian(full, y, p, v)
                for j, term in enumerate(["period", "sex", "interaction"]):
                    se = c[j - 3, j - 3] ** 0.5
                    val = b[j - 3]
                    df = 10 if j == 0 else 9
                    half = t.ppf(0.975, df) * se
                    records.append(
                        [
                            label,
                            start,
                            cut,
                            end,
                            minimum,
                            matched,
                            n,
                            mode,
                            term,
                            inv(val),
                            inv(val - half),
                            inv(val + half),
                            2 * t.sf(abs(val / se), df),
                        ]
                    )
                if matched:
                    continue
                models = [
                    X,
                    np.c_[X, h],
                    np.c_[X, m],
                    np.c_[X, h, m],
                    np.c_[X, h, m, h * m],
                ]
                dev = np.array([ml(x, y, p, v)[0] for x in models])
                if not prefix and start == 2 and mode == "adjusted":
                    for j, design in enumerate(models):
                        sq = []
                        for person in np.unique(p):
                            train = p != person
                            _, coef = ml(design[train], y[train], p[train], v[train])
                            sq.append(np.mean((y[~train] - design[~train] @ coef) ** 2))
                        cv.append([label, cut, j, len(sq), np.sqrt(np.mean(sq))])
                par = np.array([x.shape[1] + 3 for x in models])
                A = dev + 2 * par
                B = dev + np.log(n) * par
                candidates.append(
                    [
                        label,
                        start,
                        cut,
                        end,
                        n,
                        mode,
                        *list(A - A.min()),
                        *list(B - B.min()),
                        chi2.sf(dev[3] - dev[4], 1),
                    ]
                )


def save(rows, cols, group, name):
    f = pd.DataFrame(rows, columns=cols.split())
    f["holm"] = f.groupby(group.split()).p.transform(a.paired.holm)
    f.to_csv(out / (prefix + name), index=False, float_format="%.8g")
    return f


r = save(
    records,
    "signal start cut end min complete_pairs sessions model effect estimate low high p",
    "start cut model effect complete_pairs",
    "contrasts.csv",
)
c = save(
    candidates,
    "signal start cut end sessions model A0 A1 A2 A3 A4 B0 B1 B2 B3 B4 p",
    "start cut model",
    "model_comparison.csv",
)
print(
    r.query('model=="adjusted" and complete_pairs==False and (start==2 or cut==30)')
    .round(3)
    .to_string(index=False)
)
print(c.query('model=="adjusted" and start==2').round(3).to_string(index=False))

if cv:
    pd.DataFrame(
        cv, columns=["signal", "cut", "model", "folds", "participant_weighted_rmse"]
    ).to_csv(out / "prediction.csv", index=False)
