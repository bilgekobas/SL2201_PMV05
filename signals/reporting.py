"""Publication effect tables and participant-level validation of the primary models."""

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp, roots_hermitenorm
from scipy.optimize import minimize


def ordered(
    x,
    y,
    p,
    v,
    X,
    Y,
    allcat,
):
    # Nested Gauss-Hermite integration with analytic score for held-out refits.
    cats, code = np.unique(y, return_inverse=True)
    k = len(cats) - 1
    q = x.shape[1]
    _, pi = np.unique(p, return_inverse=True)
    _, vi, iv = np.unique(v, return_index=True, return_inverse=True)
    person = pi[vi]

    def calc(theta):
        sd = theta[-2:]
        beta = theta[:q]
        cuts = theta[q:-2]
        c = np.r_[-np.inf, cuts[0], cuts[0] + np.cumsum(np.exp(cuts[1:])), np.inf]
        eta = (
            (x @ beta)[:, None, None]
            + sd[0] * z[None, :, None]
            + sd[1] * z[None, None, :]
        )
        u = expit(c[code + 1, None, None] - eta)
        l = expit(c[code, None, None] - eta)
        prob = np.maximum(u - l, 1e-100)
        bv = np.zeros((len(vi), len(z), len(z)))
        np.add.at(bv, iv, np.log(prob))
        bv += lw
        vv = logsumexp(bv, axis=2)
        bp = np.zeros((pi.max() + 1, len(z)))
        np.add.at(bp, person, vv)
        bp += lw
        pp = logsumexp(bp, axis=1)
        wt = np.exp(bv - vv[:, :, None] + (bp - pp[:, None])[person, :, None])[iv]
        grad = wt * (u + l - 1)
        cut = np.bincount(
            code + 1, weights=(wt * u * (1 - u) / prob).sum((1, 2)), minlength=k + 2
        ) - np.bincount(
            code, weights=(wt * l * (1 - l) / prob).sum((1, 2)), minlength=k + 2
        )
        gc = np.cumsum(cut[1:-1][::-1])[::-1] * np.r_[1, np.exp(cuts[1:])]
        return -pp.sum(), -np.r_[
            x.T @ grad.sum((1, 2)), gc, grad.sum((0, 2)) @ z, grad.sum((0, 1)) @ z
        ]

    cum = np.bincount(code).cumsum()[:-1] / len(y)
    logit = np.log(cum / (1 - cum))
    start = np.r_[np.zeros(q), logit[0], np.log(np.diff(logit)), 0.6, 0.4]
    for nodes in [13, 25]:
        z, w = roots_hermitenorm(nodes)
        w /= np.sqrt(2 * np.pi)
        lw = np.log(w)
        fits = [
            minimize(
                calc,
                np.r_[start[:-2], sd],
                jac=True,
                method="L-BFGS-B",
                bounds=[(None, None)] * (q + 1) + [(-10, 5)] * (k - 1) + [(0, 7)] * 2,
                options={"ftol": 1e-12, "maxiter": 500},
            )
            for sd in (
                [start[-2:], [2, 0.6], [0.6, 2]] if nodes <= 15 else [start[-2:]]
            )
        ]
        f = min((r for r in fits if r.success), key=lambda r: r.fun)
        start = f.x
    cuts = start[q:-2]
    c = np.r_[-np.inf, cuts[0], cuts[0] + np.cumsum(np.exp(cuts[1:])), np.inf]
    thresholds = c[np.searchsorted(cats, allcat[:-1], side="right")]
    pred = (
        expit(
            thresholds[None, :, None]
            - (X @ start[:q])[:, None, None]
            - np.linalg.norm(start[-2:]) * z
        )
        @ w
    )
    return ((pred - (Y[:, None] <= allcat[:-1])) ** 2).sum(1)


def publish(a, d=None):
    m = a.m
    if d is None:
        d, _ = m.load()
    out = a.out
    primary = pd.read_csv(out / "session_contrasts.csv")
    paired = pd.read_csv(out / "session_effects.csv")
    keys = ["Family", "Outcome", "Comparison", "Contrast"]
    primary = primary[
        primary.Family.isin(["Physiology", "Questionnaire"])
        & primary.Comparison.eq("Scenario")
    ]
    result = primary.merge(
        paired.drop(columns=["Scale"]), on=keys, validate="one_to_one"
    )
    assert len(result) == 42
    a.save(result, "effect_sizes")
    summary = []
    for key, label in (
        a.paired.FAMILIES["Physiology"] | a.paired.FAMILIES["Questionnaire"]
    ).items():
        g = d.dropna(subset=[key])
        p = g["part-id"].to_numpy()
        v = g.visit.values
        vote = key in a.paired.ORDINAL
        y = m.response_transform(key, g[key].to_numpy())
        x = np.array(
            [
                a.mixed.row(sc, int(h == "Afternoon"), o, not vote)
                for sc, h, o in zip(g.scenario, g.cluster, g.order)
            ]
        )
        if vote:
            x = x[:, 1:]
        valid = [
            i for i in np.unique(p) if np.linalg.matrix_rank(x[p != i]) == x.shape[1]
        ]
        losses = []
        for i in valid:
            tr = p != i
            args = (x[tr], y[tr], p[tr], v[tr])
            if vote:
                cats = np.unique(y)
                err = ordered(*args, x[~tr], y[~tr], cats)
                baseline = (y[tr, None] <= cats[:-1]).mean(axis=0)
                ref = ((baseline - (y[~tr, None] <= cats[:-1])) ** 2).sum(axis=1)
            else:
                b, _, _ = a.mixed.gaussian(*args)
                err = (y[~tr] - x[~tr] @ b) ** 2
                ref = (y[~tr] - y[tr].mean()) ** 2
            losses.append([err.mean(), ref.mean(), len(err)])
        losses = np.array(losses)
        model, ref = losses[:, :2].mean(0)
        if not vote:
            model, ref = np.sqrt([model, ref])
        metric = "RPS" if vote else "log RMSE" if key in a.paired.LOG else "RMSE"
        summary.append(
            [
                label,
                len(y),
                len(np.unique(p)),
                len(valid),
                int(losses[:, 2].sum()),
                metric,
                model,
                ref,
                int((losses[:, 0] < losses[:, 1]).sum()),
            ]
        )
    a.save(
        pd.DataFrame(
            summary,
            columns=[
                "Outcome",
                "sessions",
                "participants",
                "folds",
                "tested",
                "metric",
                "model",
                "reference",
                "wins",
            ],
        ),
        "participant_validation",
    )


if __name__ == "__main__":
    import analysis

    publish(analysis)
