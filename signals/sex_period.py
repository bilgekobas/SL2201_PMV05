"""Run from the repository root, using the prepared project environment."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, load, phys, sc
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import chi2, t, ttest_ind

out = Path(__file__).parent / "revision" / "period"
out.mkdir(exist_ok=True)
archive = Path(__file__).parent.parent / "04 Model Outputs/04_SexTime_Outputs"
old = pd.read_excel(archive / "MixedLM_SexTime_Omnibus.xlsx")
coef = pd.read_excel(archive / "MixedLM_SexTime_ModelOutputs.xlsx")
d, _, _ = load()


def fit(X, y, p, v):
    n = len(y)
    P = (p[:, None] == p).astype(float)
    V = (v[:, None] == v).astype(float)

    def profile(q, full=False):
        B = q[0] * P + q[1] * V
        chol = cho_factor(np.eye(n) + B)
        vx = cho_solve(chol, X)
        b = np.linalg.solve(X.T @ vx, vx.T @ y)
        fixed = X @ b
        r = y - fixed
        u = cho_solve(chol, r)
        var = r @ u / n
        obj = n * np.log(var) + 2 * np.log(np.diag(chol[0])).sum()
        if not full:
            return obj
        vf = fixed.var(ddof=1)
        vr = (B @ u).var(ddof=1)
        return obj, vf / (vf + vr + var), b

    fits = [
        minimize(
            profile,
            x,
            bounds=[(0, 1e4)] * 2,
            method="L-BFGS-B",
            options={"ftol": 1e-12},
        )
        for x in [[0, 0], [1, 1], [10, 0.1], [0.1, 10]]
    ]
    assert sum(f.success for f in fits) >= 2
    return profile(min((f for f in fits if f.success), key=lambda f: f.fun).x, True)


def design(s, h, o, m):
    return np.r_[
        a.mixed.row(s, h, o, True),
        m,
        *[m * (s == j) for j in sc[1:]],
        *[m * h * (s == j) for j in sc],
    ]


summary = []
effects = []
checks = []
raw = []
for key, oldname in zip(
    [*phys, "eda_tonic"], ["skin_temp", "EDA_Tonic", "hr_clean", "rmssd", "EDA_Tonic"]
):
    natural = len(summary) == 4
    log = key in ("rmssd", "eda_tonic") and not natural
    name = phys[key] if not natural else "EDA in µS"
    z = d.dropna(subset=[key]).copy()
    y = z[key].to_numpy()
    if log:
        y = np.log(y)
    p = z["part-id"].to_numpy()
    v = z.visit.to_numpy()
    X = np.array(
        [
            design(s, int(h == "Afternoon"), o, int(m == "M"))
            for s, h, o, m in zip(z.scenario, z.cluster, z.order, z.sex)
        ]
    )
    assert np.linalg.matrix_rank(X) == 19
    common = np.c_[X[:, :-4], X[:, -4:].sum(axis=1)]
    null = fit(X[:, :-4], y, p, v)
    single = fit(common, y, p, v)
    full = fit(X, y, p, v)
    lr = null[0] - full[0]
    delta = full[1] - null[1]
    b, cov, _ = a.mixed.gaussian(X, y, p, v)
    oldrow = old[old.iloc[:, 0] == oldname].iloc[0]
    summary.append(
        [
            name,
            len(y),
            *oldrow.iloc[[1, 3, 6, 7]],
            lr,
            chi2.sf(lr, 4),
            delta,
            np.sqrt(delta / (1 - full[1])) if delta >= 0 else np.nan,
            single[0] - full[0],
            chi2.sf(single[0] - full[0], 3),
        ]
    )

    def calc(w, b=b, cov=cov, log=log):
        est = w @ b
        se = np.sqrt(w @ cov @ w)
        q = t.ppf(0.975, 9) * se
        vals = np.array([est, est - q, est + q])
        return [*(np.exp(vals) if log else vals), 2 * t.sf(abs(est / se), 9)]

    shifts = np.array(
        [[design(s, 1, 1, m) - design(s, 0, 1, m) for m in [0, 1]] for s in sc]
    )
    for label, (w, m) in zip([*sc, "All"], [*shifts, shifts.mean(0)]):
        effects.append([name, label, *calc(w)[:3], *calc(m)[:3], *calc(m - w)])
    if key == "rmssd":
        continue
    tab = z.assign(y=y).pivot(
        index=["part-id", "sex", "scenario"], columns="cluster", values="y"
    )
    di = (tab.Afternoon - tab.Morning).unstack("scenario")
    arr = di.mean(axis=1)
    men = arr.xs("M", level="sex")
    women = arr.xs("F", level="sex")
    assert np.allclose(
        [women.mean(), men.mean()], [shifts.mean(0)[i] @ b for i in [0, 1]]
    )
    stat = ttest_ind(men, women, equal_var=False)
    ci = stat.confidence_interval()

    indices = np.array(list(combinations(range(11), 6)))
    A = di.to_numpy()
    perms = A[indices].sum(1) / 6 - (A.sum(0) - A[indices].sum(1)) / 5
    obs = A[arr.index.get_level_values("sex") == "M"].mean(0) - A[
        arr.index.get_level_values("sex") == "F"
    ].mean(0)
    perm = np.mean(np.sum(perms**2, 1) >= obs @ obs - 1e-12)
    val = np.array([men.mean() - women.mean(), ci.low, ci.high])
    checks.append([name, *(np.exp(val) if log else val), stat.pvalue, perm])
    if natural:
        q = coef[coef.variable == "EDA_Tonic"]
        for s in sc:

            def earlier(m, q=q, s=s):
                return sum(
                    r.estimate
                    for r in q.itertuples()
                    if "[T.Afternoon]" in r.term
                    and ("scenario" not in r.term or "[T." + s + "]" in r.term)
                    and (m or "[T.M]" not in r.term)
                )

            raw.append(
                [
                    s,
                    earlier(False),
                    earlier(True),
                    di.xs("F", level="sex")[s].mean(),
                    di.xs("M", level="sex")[s].mean(),
                ]
            )
for file, rows, cols in [
    (
        "block",
        summary,
        "outcome n old_LR old_p old_delta old_f LR p delta f three_way_LR three_way_p",
    ),
    (
        "period",
        effects,
        "outcome scenario women wlo whi men mlo mhi interaction low high p",
    ),
    ("checks", checks, "outcome estimate low high Welch_p permutation_block_p"),
    (
        "eda_changes",
        raw,
        "scenario original_women original_men updated_women updated_men",
    ),
]:
    t1 = pd.DataFrame(rows, columns=cols.split())
    if file == "block":
        for col in ["p", "three_way_p"]:
            t1.loc[:2, col + "_holm"] = a.paired.holm(t1.loc[:2, col])
    if file == "period":
        for mask in [t1.scenario.eq("All"), t1.scenario.ne("All")]:
            ix = mask & t1.outcome.isin(list(phys.values())[:3])
            t1.loc[ix, "holm"] = a.paired.holm(t1.loc[ix, "p"])
    t1.to_csv(out / (file + ".csv"), index=False)
    print(t1.round(4).to_string(index=False))
