"""Hierarchy-respecting ML comparisons of session medians for Table 5."""

from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, load, phys
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import chi2

dst = Path(__file__).parent.parent / "results"
d, _, _ = load()
d = d.sort_values(["part-id", "visit", "cluster"])
assert len(d) == 88 and d.groupby(["part-id", "visit"]).size().eq(2).all()
s = pd.get_dummies(d.scenario, drop_first=True, dtype=float).to_numpy()
h = d.cluster.eq("Afternoon").to_numpy(float)[:, None]
m = d.sex.eq("M").to_numpy(float)[:, None]
controls = np.column_stack(
    [np.ones(88), pd.get_dummies(d.order, drop_first=True, dtype=float)]
)
terms = {
    "Configuration": s,
    "Period": h,
    "Sex": m,
    "Configuration × period": s * h,
    "Configuration × sex": s * m,
    "Sex × period": m * h,
    "Configuration × sex × period": s * h * m,
}
P = np.kron(np.eye(11), np.ones((8, 8)))
V = np.kron(np.eye(44), np.ones((2, 2)))
assert np.array_equal(
    P, np.equal.outer(d["part-id"].to_numpy(), d["part-id"].to_numpy())
)
assert np.array_equal(V, np.equal.outer(d.visit.to_numpy(), d.visit.to_numpy()))


def fit(x, y):
    n = len(y)
    assert np.linalg.matrix_rank(x) == x.shape[1]

    def calc(q, report=False):
        B = q[0] * P + q[1] * V
        ch = cho_factor(np.eye(n) + B)
        vx = cho_solve(ch, x)
        beta = np.linalg.solve(x.T @ vx, vx.T @ y)
        eta = x @ beta
        r = y - eta
        u = cho_solve(ch, r)
        sigma = r @ u / n
        score = n * np.log(sigma) + 2 * np.log(np.diag(ch[0])).sum()
        if not report:
            return score
        vf = eta.var(ddof=1)
        vr = (B @ u).var(ddof=1)
        # Also keep the historical fitted-contribution definition for comparison.
        va, vb = q * sigma
        return {
            "loglik": -0.5 * (score + n * (1 + np.log(2 * np.pi))),
            "fixed_var": vf,
            "participant_var": va,
            "visit_var": vb,
            "residual_var": sigma,
            "R2m": vf / (vf + va + vb + sigma),
            "R2c": (vf + va + vb) / (vf + va + vb + sigma),
            "legacy_R2": vf / (vf + vr + sigma),
        }

    attempts = [
        minimize(
            calc,
            seed,
            jac="3-point",
            method="L-BFGS-B",
            bounds=[(0, 1e4)] * 2,
            options={"ftol": 1e-13},
        )
        for seed in [[0, 0], [1, 1], [10, 0.1], [0.1, 10]]
    ]
    fits = sorted([f for f in attempts if f.success], key=lambda f: f.fun)
    assert len(fits) >= 2 and fits[1].fun - fits[0].fun < 1e-5
    return calc(fits[0].x, True)


results = []
stats = []
for k in list(phys)[:3]:
    y = a.m.response_transform(k, d[k].to_numpy())
    cache = {}

    def model(ids, cache=cache, y=y, k=k):
        ids = tuple(ids)
        if ids not in cache:
            x = np.column_stack([controls] + [terms[i] for i in ids])
            cache[ids] = fit(x, y)
            stats.append(dict(outcome=phys[k], terms=" + ".join(ids), **cache[ids]))
        return cache[ids]

    for i, (name, term) in enumerate(terms.items()):
        names = list(terms)[: 3 if i < 3 else 6 if i < 6 else 7]
        full = model(names)
        red = model([v for v in names if v != name])
        LR = 2 * (full["loglik"] - red["loglik"])
        diff = full["R2m"] - red["R2m"]
        df = term.shape[1]
        assert LR >= -1e-7
        results.append(
            {
                "outcome": phys[k],
                "term": name,
                "df": df,
                "LR": LR,
                "p": chi2.sf(LR, df),
                "R2_reduced": red["R2m"],
                "R2_full": full["R2m"],
                "delta": diff,
                "f": np.sqrt(diff / (1 - full["R2m"])) if diff >= 0 else np.nan,
                "legacy_delta": full["legacy_R2"] - red["legacy_R2"],
            }
        )
r = pd.DataFrame(results)
r["holm"] = a.paired.holm(r.p)
r.to_csv(dst / "table5.csv", index=False)
pd.DataFrame(stats).to_csv(dst / "table5_fits.csv", index=False)
print(r.round(5).to_string(index=False))
