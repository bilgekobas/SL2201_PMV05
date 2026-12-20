"""Run from the prepared repository root, with the project Python environment."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from paper import key, load
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import chi2, t

dest = Path(__file__).parent / "revision" / "serial"
dest.mkdir(exist_ok=True)
d, _, fr = load()
fr = (
    fr.join(d.groupby("part-id").sex.first(), on="part-id")
    .dropna(subset=["eda_tonic"])
    .sort_values(key + ["unix"])
)
old = pd.read_excel(
    "04 Model Outputs/04_SexTime_Outputs/MixedLM_SexTime_Omnibus.xlsx"
).iloc[1]
assert np.isclose(np.sqrt(old.iloc[6] / (1 - old.iloc[4])), old.iloc[7])
print("archived", old.iloc[4], old.iloc[6], old.iloc[7], flush=True)
rows = []
fits = []
effects = []


def run(label, early=True, log=False, ar=True, extra=False):
    z = fr[fr["time-elapsed"].between(2, 178)] if early else fr
    u = z.drop_duplicates(key)
    assert len(u) == 88
    y = z.eda_tonic.to_numpy()
    if log:
        y = np.log(y)
    gap = z.groupby(key).unix.diff().fillna(0).to_numpy() / 60
    first = gap == 0
    idx = first.cumsum() - 1
    assert first.sum() == 88 and gap.min() == 0
    count = np.bincount(idx)
    prev = np.roll(y, 1)
    nxt = ~first
    s = np.array([u.scenario.eq(k) for k in ["T2", "T3", "T4"]]).astype(float).T
    m = u.sex.eq("M").to_numpy(float)
    h = u.cluster.eq("Afternoon").to_numpy(float)
    base = np.c_[np.ones(88), s, m, h, s * m[:, None], s * h[:, None]]
    if extra:
        base = np.c_[base, *[u.order.eq(i) for i in [2, 3, 4]]]
    cells = np.c_[1 - s.sum(1), s]
    X = np.c_[base, cells * (m * h)[:, None]]
    pp = u["part-id"].to_numpy()
    P = (pp[:, None] == pp).astype(float)
    V = P * (u.scenario.to_numpy()[:, None] == u.scenario.to_numpy())
    H = np.c_[np.ones(88), h]
    # Collapse the OU precision products within each session by elapsed gap.
    gs, ix = np.unique(gap[nxt], return_inverse=True)
    D = np.zeros((len(gs), 88))
    F = D.copy()
    L = D.copy()
    for mat, vec in [(D, np.ones(len(y))), (F, y), (L, prev)]:
        np.add.at(mat, (ix, idx[nxt]), vec[nxt])

    def sums(rho):
        a = rho**gs
        inv = 1 / (1 - a * a)
        w = 1 + ((1 - a) / (1 + a)) @ D
        b = y[first] + (1 / (1 + a)) @ F - (a / (1 + a)) @ L
        sy = y[first] @ y[first] + inv @ yy - (2 * a * inv) @ yp + (a * a * inv) @ ll
        return w, b, sy, np.log1p(-a * a) @ D.sum(1)

    yy, yp, ll = [
        np.bincount(ix, weights=val[nxt]) for val in (y * y, y * prev, prev * prev)
    ]

    def solve(x, tag):
        def profile(q, final=False):
            l = np.array([[q[0], 0], [q[1], q[2]]])
            U = H @ l
            B = P * (U @ U.T)
            if extra:
                B += q[3] * V + q[4] * np.eye(88)
            rho = q[-1] if ar else 0
            w, b, sy, ld = sums(rho)
            a = b / w
            A = B + np.diag(1 / w)
            chol = cho_factor(A)
            vx = cho_solve(chol, x)
            info = x.T @ vx
            beta = np.linalg.solve(info, vx.T @ a)
            eta = x @ beta
            r = a - eta
            res = sy - a @ b + r @ cho_solve(chol, r)
            var = res / len(y)
            loss = (
                len(y) * np.log(var)
                + ld
                + np.log(w).sum()
                + 2 * np.log(np.diag(chol[0])).sum()
            )
            if not final:
                return loss
            fitted = B @ cho_solve(chol, r)
            vf = eta[idx].var(ddof=1)
            vb = fitted[idx].var(ddof=1)
            r2 = vf / (vf + vb + var)
            marginal = vf / (vf + var * (1 + np.average(B.diagonal(), weights=count)))
            # Check compressed likelihood against explicitly whitened innovations.
            a0 = np.where(first, 0.0, rho**gap)
            e = y - (eta + fitted)[idx]
            innov = (e - a0 * np.roll(e, 1)) / np.sqrt(1 - a0 * a0)
            assert np.isclose(
                innov @ innov + fitted @ cho_solve(chol, r), res, rtol=1e-7
            )
            lag = np.corrcoef(innov[nxt], np.roll(innov, 1)[nxt])[0, 1]
            return loss, r2, marginal, beta, np.linalg.inv(info) * var, rho, lag, a, w

        seeds = [[1, 0, 0.5], [0.4, 0, 0.1], [1, -0.4, 1]]
        attempts = []
        for i, q in enumerate(seeds):
            seed = (
                q
                + ([[0.5, 0.1], [0.05, 0.5], [0.0, 0.0]][i] if extra else [])
                + ([[0.96], [0.8], [0.99]][i] if ar else [])
            )
            bounds = (
                [(0, 100), (-100, 100), (0, 100)]
                + ([(0, 10000)] * 2 if extra else [])
                + ([(0.00001, 0.99999)] if ar else [])
            )
            fit = minimize(
                profile,
                seed,
                method="L-BFGS-B",
                jac="3-point",
                bounds=bounds,
                options={"ftol": 1e-13, "maxiter": 600, "maxls": 60},
            )
            if fit.success:
                attempts.append(fit)
        assert len(attempts) >= 2
        best = min(attempts, key=lambda v: v.fun)
        result = profile(best.x, True)
        fits.append(
            [
                label,
                tag,
                result[0],
                result[1],
                result[2],
                result[5],
                result[6],
                len(attempts),
                sorted(f.fun for f in attempts)[1] - best.fun,
            ]
        )
        return result

    red = solve(base, "reduced")
    full = solve(X, "full")
    lr = red[0] - full[0]
    delta = full[1] - red[1]
    f = np.sqrt(delta / (1 - full[1])) if delta >= 0 else np.nan
    if label == "Original-style IID":
        assert np.isclose(lr, 38.49358554, atol=0.0001) and np.isclose(
            delta, 0.05658158, atol=1e-5
        )
    # Participant check uses the same pooled full-model decay for all profiles.
    a = full[-2]
    q = pd.Series(a, index=pd.MultiIndex.from_frame(u[key])).unstack("cluster")
    A = (q.Afternoon - q.Morning).unstack("scenario")
    M = u.groupby("part-id").sex.first().reindex(A.index).eq("M").to_numpy()
    A = A.to_numpy()
    ids = np.array(list(combinations(range(11), 6)))
    sim = A[ids].sum(1) / 6 - (A.sum(0) - A[ids].sum(1)) / 5
    obs = A[M].mean(0) - A[~M].mean(0)
    perm = (np.sum(sim**2, axis=1) >= obs @ obs - 1e-10).mean()
    for i, scenario in enumerate(["T1", "T2", "T3", "T4", "Average"]):
        k = np.eye(4)[i] if i < 4 else np.ones(4) / 4
        b = k @ full[3][-4:]
        se = np.sqrt(k @ full[4][-4:, -4:] @ k)
        ci = t.ppf(0.975, 9) * se
        vals = np.array([b, b - ci, b + ci])
        effects.append([label, scenario, *(np.exp(vals) if log else vals)])
    rows.append(
        [
            label,
            len(y),
            full[5],
            full[6],
            lr,
            chi2.sf(lr, 4),
            perm,
            red[1],
            full[1],
            delta,
            f,
            full[2] - red[2],
        ]
    )
    print(label, np.round(rows[-1][1:], 6), effects[-1], flush=True)
    for file, vals, cols in [
        (
            "results",
            rows,
            "model observations rho1 innovation_lag1 LR p participant_check R2_reduced R2_full delta_R2 f variance_component_delta",
        ),
        (
            "diagnostics",
            fits,
            "model fit criterion R2 component_R2 rho1 innovation_lag1 solutions best_two_gap",
        ),
        ("interactions", effects, "model scenario estimate low high"),
    ]:
        pd.DataFrame(vals, columns=cols.split()).to_csv(
            dest / (file + ".csv"), index=False
        )


run("Original-style IID", ar=False)
run("Matched AR")
run("Matched log AR", log=True)
run("Extended AR", early=False, extra=True)
run("Extended log AR", early=False, extra=True, log=True)
