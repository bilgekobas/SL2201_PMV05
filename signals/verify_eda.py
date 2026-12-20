"""Diagnostic only, not for participant-level inference. Uses updated minutes and the original model terms."""

import numpy as np
import pandas as pd
from paper import load
from scipy.optimize import minimize
from scipy.stats import chi2

d, _, fr = load()
fr = fr.join(d.groupby("part-id").sex.first(), on="part-id")
fr = fr[fr["time-elapsed"].between(2, 178)]
out = []
for k in ["eda_tonic"]:
    z = fr.dropna(subset=[k])
    y = z[k].to_numpy()
    s = np.array([z.scenario.eq(t) for t in ["T2", "T3", "T4"]]).astype(float).T
    m = z.sex.eq("M").to_numpy(float)
    h = z.cluster.eq("Afternoon").to_numpy(float)
    base = np.c_[np.ones(len(z)), s, m, h, s * m[:, None], s * h[:, None]]
    design = np.c_[base, m * h, s * (m * h)[:, None]]
    p = pd.factorize(z["part-id"])[0]
    g = p * 2 + h.astype(int)
    n = np.bincount(g, minlength=22)

    def fit(x, slope, y=y, g=g, n=n, p=p, h=h):
        # Project onto the participant-period means and orthogonal deviations.
        D = np.c_[x, y]
        mu = np.zeros((22, D.shape[1]))
        np.add.at(mu, g, D)
        mu /= np.maximum(1, n[:, None])
        W = D - mu[g]
        G = W.T @ W
        S = mu * np.sqrt(n[:, None])

        def obj(par, show=False):
            L = (
                np.array([[par[0], 0], [par[0] + par[1], par[2]]])
                if slope
                else np.array([[par[0]], [par[0]]])
            )
            B = L @ L.T
            a = G.copy()
            det = 0
            re = np.zeros(len(y))
            for j in range(0, 22, 2):
                ix = slice(j, j + 2)
                A = S[ix]
                v = np.eye(2) + np.sqrt(np.outer(n[ix], n[ix])) * B
                det += np.linalg.slogdet(v)[1]
                a += A.T @ np.linalg.solve(v, A)
            b = np.linalg.solve(a[:-1, :-1], a[:-1, -1])
            res = (a[-1, -1] - a[-1, :-1] @ b) / len(y)
            ll = len(y) * np.log(res) + det
            if not show:
                return ll
            pred = x @ b
            deviations = y - pred
            for i in range(11):
                r = p == i
                F = np.eye(2)[h[r].astype(int)]
                re[r] = (
                    F
                    @ B
                    @ np.linalg.solve(np.eye(2) + F.T @ F @ B, F.T @ deviations[r])
                )
            var = pred.var(ddof=1)
            return ll, var / (var + re.var(ddof=1) + res)

        fits = [
            minimize(
                obj,
                init,
                method="L-BFGS-B",
                bounds=[(0, None), (None, None), (0, None)] if slope else [(0, None)],
                options={"ftol": 1e-12},
            )
            for init in (
                [[1, 0, 0.5], [0.4, 0, 0.05], [1, -0.5, 1]] if slope else [[1], [0.3]]
            )
        ]
        return obj(min((r for r in fits if r.success), key=lambda r: r.fun).x, True)

    if np.linalg.matrix_rank(design) < 16:
        continue
    for slope in [True]:
        full, r = fit(design, slope)
        red, r0 = fit(base, slope)
        out.append(
            [
                k,
                len(y),
                slope,
                red - full,
                chi2.sf(red - full, 4),
                r - r0,
                r,
                r0,
                np.sqrt((r - r0) / (1 - r)),
            ]
        )
result = pd.DataFrame(
    out,
    columns=[
        "outcome",
        "minutes",
        "random_period_slope",
        "LR",
        "nominal_p",
        "delta",
        "full",
        "reduced",
        "f",
    ],
)
print(result.to_string(index=False))
result.to_csv("signals/revision/serial/independent_check.csv", index=False)


s = pd.read_csv("signals/revision/serial/results.csv")
np.testing.assert_allclose(s.f, np.sqrt(s.delta_R2 / (1 - s.R2_full)), rtol=1e-10)
np.testing.assert_allclose(s.iloc[0].f, result.f.iloc[0], atol=1e-5)
assert s.iloc[0].observations == s.iloc[1].observations
print("Independent check passed.")
