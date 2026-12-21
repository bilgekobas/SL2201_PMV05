"""Exploratory session-level sex contrasts. Run after paper.py."""

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, load, pers, phys, sc
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import f, nct, t

dest = Path(__file__).parent.parent / "results"
d, _, _ = load()
d = d.sort_values(["part-id", "scenario", "cluster"])
assert (
    d.groupby("part-id").size().eq(8).all()
    and d.groupby("part-id").sex.nunique().eq(1).all()
)
person = d["part-id"].to_numpy()
male = d.sex.eq("M").to_numpy()
assert len(np.unique(person[male])) == 6 and len(np.unique(person[~male])) == 5
df = 9


def row(s, h, o, m):
    return np.r_[
        a.mixed.row(s, h == "Afternoon", o, True), m, *[m * (s == j) for j in sc[1:]]
    ]


X = np.array([row(*v) for v in zip(d.scenario, d.cluster, d.order, male)])
assert X.shape == (88, 15) and np.linalg.matrix_rank(X) == 15
design = {
    (s, m): np.mean([row(s, h, o, m) for h, o in product(pers, range(1, 5))], axis=0)
    for s, m in product(sc, [0, 1])
}
contrast = np.stack([design[s, 1] - design[s, 0] for s in sc])
H = contrast[1:] - contrast[0]
levels = []
tests = []
joint = []


def group_g(y):
    # Per-person averages on the fitted scale. Independent groups.
    u = y.reshape(11, -1).mean(1)
    group = male.reshape(11, 8)[:, 0]
    sd = np.sqrt((5 * u[group].var(ddof=1) + 4 * u[~group].var(ddof=1)) / df)
    delta = (u[group].mean() - u[~group].mean()) / sd
    g = delta * np.exp(gammaln(df / 2) - gammaln((df - 1) / 2)) / np.sqrt(df / 2)
    scale = np.sqrt(1 / 5 + 1 / 6)
    bounds = [
        brentq(lambda nc: nct.cdf(delta / scale, df, nc) - q, -10, 10) * scale
        for q in (0.975, 0.025)
    ]
    return [g, *bounds]


def permutation(y):
    # Within-person contrasts remove persistent individual levels. Use all
    # assignments of five and six intact profiles, retaining visit order.
    def center(x):
        z = x.reshape(11, 8, -1)
        return (z - z.mean(1, keepdims=True)).reshape(88, -1)

    u = center(y)
    base = center(X[:, 1:11])

    def rss(x):
        r = u - x @ np.linalg.lstsq(x, u, rcond=None)[0]
        return (r * r).sum()

    observed = rss(np.c_[base, center(X[:, -3:])])
    scores = []
    for ids in combinations(range(11), 6):
        group = np.repeat(np.isin(np.arange(11), ids), 8)
        scores.append(rss(np.c_[base, center(group[:, None] * X[:, 1:4])]))
    assert len(scores) == 462 and np.isclose(scores, observed).any()
    return np.mean(np.array(scores) <= observed + 1e-9)


for key in list(phys)[:3]:
    log = key == "eda_tonic"
    outcome = phys[key]
    y = a.m.response_transform(key, d[key].to_numpy())
    assert np.isfinite(y).all()
    b, cov, sd = a.mixed.gaussian(X, y, person, d.visit.to_numpy())

    def effect(w):
        val = w @ b
        se = np.sqrt(w @ cov @ w)
        q = t.ppf(0.975, df) * se
        out = np.array([val, val - q, val + q])
        return list(np.exp(out) if log else out), 2 * t.sf(abs(val / se), df)

    for (s, m), w in design.items():
        levels.append([outcome, s, ["Women", "Men"][m], *effect(w)[0]])

    def test(kind, label, w, raw):
        eff, p = effect(w)
        tests.append(
            [
                outcome,
                kind,
                label,
                "ratio" if log else "difference",
                *eff,
                *group_g(raw),
                p,
            ]
        )

    test("Overall", "All", contrast.mean(0), y)
    for i, s in enumerate(sc):
        test("Within", s, contrast[i], y[d.scenario.eq(s)])
    for i, j in combinations(range(4), 2):
        test(
            "Interaction",
            sc[j] + " vs " + sc[i],
            contrast[j] - contrast[i],
            y[d.scenario.eq(sc[j])] - y[d.scenario.eq(sc[i])],
        )
    stat = (H @ b) @ np.linalg.solve(H @ cov @ H.T, H @ b) / 3
    joint.append([outcome, stat, f.sf(stat, 3, df), permutation(y), *sd])
    # Balanced design check: fixed contrasts coincide with OLS under this covariance.
    np.testing.assert_allclose(
        contrast @ b, contrast @ np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-6
    )
lev = pd.DataFrame(levels, columns="outcome scenario sex estimate low high".split())
res = pd.DataFrame(
    tests,
    columns="outcome family contrast scale estimate low high g g_low g_high p".split(),
)
om = pd.DataFrame(
    joint, columns="outcome F p permutation_p subject_sd visit_sd residual_sd".split()
)
res["holm"] = res.groupby("family").p.transform(a.paired.holm)
om["holm"] = a.paired.holm(om.p)
om["permutation_holm"] = a.paired.holm(om.permutation_p)
assert len(res) == 33 and res.notna().all().all() and len(lev) == 24
for tab, name in [
    (res, "sex_contrasts"),
    (om, "sex_omnibus"),
    (lev, "sex_adjusted_levels"),
]:
    tab.to_csv(dest / (name + ".csv"), index=False)
print(om.round(4).to_string(index=False))
print(res[res.family.ne("Interaction") | res.p.lt(0.2)].round(3).to_string(index=False))
