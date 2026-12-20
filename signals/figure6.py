"""Run from the prepared repository root."""

from pathlib import Path

import numpy as np
import pandas as pd
from paper import a, load, out, pers, phys, sc

g = a.module(16).g
d, q, fr = load()
dest = Path(__file__).parent / "revision"
g.OUT = dest / "Figures"
g.OUT.mkdir(parents=True, exist_ok=True)


def read(s):
    return pd.read_csv(out / (s + ".csv"))


model = read("all_contrasts")
keys = list(phys)[:3]
names = ["Wrist skin temperature (°C)", "Tonic EDA (µS)", "Heart rate (bpm)"]
K = "#151515"
P = "#E91858"
G = "#515151"
L = "#B5B5B5"
C = [K, "#229C9C", "#E49912", P]


def new(w, h):
    global f
    f = g.Figure(w, h)


def txt(x, y, s, size=16, c=K, b=400, anchor="middle"):
    f.text(x, y, str(s).replace("-", "−"), size, c, b, anchor)


def ln(x, y, X, Y, c=K, w=1.6, dash="none"):
    f.line(x, y, X, Y, c, w, dash)


def rect(x, y, w, h, c):
    f.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


def point(x, y, c=K, r=4, open=False):
    f.dot(x, y, c, open, r)


def err(x, y, v, l, h, c=K, r=4, cap=5, open=False):
    ln(x, y(l), x, y(h), c, 2)
    for t in (l, h):
        ln(x - cap, y(t), x + cap, y(t), c, 1.8)
    point(x, y(v), c, r, open)


def axis(x, t, w, h, ticks, ref=None, vertical=False, log=False):
    def y(v):
        return t + h - h * (v - ticks[0]) / (ticks[-1] - ticks[0])

    for v in ticks:
        ln(
            x,
            y(v),
            x + w,
            y(v),
            G if ref == v else L,
            1.3 if v == ref else 0.9,
            "none" if vertical or ref == v else "5 4",
        )
        ln(x - 6, y(v), x, y(v), K, 1.6)
        txt(x - 11, y(v) + 5, f"{2.0**v if log else v:g}", 15, K, 400, "end")
    ln(x, t, x, t + h, K, 2)
    ln(x, t + h, x + w, t + h, K, 2)
    return y


def ticks(v):
    lo, hi = np.nanmin(v), np.nanmax(v)
    step = next(
        k
        for i in range(-4, 5)
        for k in 10.0**i * np.array([1, 1.5, 2, 2.5, 5])
        if (hi - lo) / k <= 6
    )
    return np.arange(np.floor(lo / step), np.ceil(hi / step) + 1) * step


def axsc(x, t, w, h, ts, ref=None, log=False):
    y = axis(x, t, w, h, ts, ref, log=log)
    xs = x + (np.arange(4) + 0.5) * w / 4
    for xx, s in zip(xs, sc):
        ln(xx, t + h, xx, t + h + 6)
        txt(xx, t + h + 26, s, 17)
    return xs, y


def bracket(x1, x2, y, label, c=K, size=16):
    ln(x1, y, x2, y, c, 1.6)
    txt((x1 + x2) / 2, y - 6, label, size, c, 700 if c == K else 400)


def pv(v):
    return "<.001" if v < 0.001 else f"{v:.3f}".lstrip("0")


def selected(u):
    return u[(u.g.abs() >= 0.5) | (u.holm <= 0.1)]


# Panel a retains the original primary model. Panel b uses sex_models.py.
sex = pd.read_csv(dest / "sex_adjusted_levels.csv")
test = pd.read_csv(dest / "sex_contrasts.csv")
for panel in ["a", "b"]:
    new(1125, 466)
    txt(14, 29, "(" + panel + ")", 22, K, 700, "start")
    for i, k in enumerate(keys):
        x = 61 + i * 370
        w = 303
        txt(x + w / 2, 30, names[i], 20, K, 700)
        if panel == "a":
            values, within, *_ = a.module(16).estimate(d, k)
            vs = np.array(list(values.values())).reshape(4, 2, 3)
            if i == 1:
                vs = np.exp(vs)
                within = np.exp(within)
            sub = model[
                (model.Outcome == phys[k])
                & (model.Comparison == "Time within scenario")
            ].rename(columns={"Paired g": "g", "Model Holm p": "holm"})
            assert np.allclose(within[:, 0], sub["Model estimate"])
        else:
            vs = (
                sex[sex.outcome == phys[k]][["estimate", "low", "high"]]
                .to_numpy()
                .reshape(4, 2, 3)
            )
            sub = test[(test.outcome == phys[k]) & (test.family == "Within")].rename(
                columns={"contrast": "Contrast"}
            )
            check = vs[:, 1, 0] / vs[:, 0, 0] if i == 1 else vs[:, 1, 0] - vs[:, 0, 0]
            assert np.allclose(check, sub.estimate)
        ts = [
            np.arange(33, 36.6, 0.5),
            np.log2([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]),
            np.arange(65, 84, 3),
        ][i]
        if i == 1:
            vs = np.log2(vs)
        assert ts[0] <= vs.min() and ts[-1] >= vs.max(), (panel, k, vs)
        xs, y = axsc(x, 55, w, 240, ts, log=i == 1)
        for j, xx in enumerate(xs):
            for b, c in enumerate([K, P]):
                err(xx + (-8 if b == 0 else 8), y, *vs[j, b], c, 5, 6, b == 1)
        if len(selected(sub)):
            txt(
                x + w / 2,
                351,
                "Afternoon vs morning" if panel == "a" else "Men vs women",
                16,
                K,
                700,
            )
        for _, r in selected(sub).iterrows():
            xx = xs[sc.index(r.Contrast)]
            txt(xx, 377, f"g {r['g']:+.2f}", 15, G, 700)
            txt(xx, 398, "p " + pv(r["holm"]), 15, G)
    labels = pers if panel == "a" else ["Women (n = 5)", "Men (n = 6)"]
    for xx, c, label in zip([380, 590], [K, P], labels):
        err(xx, lambda a: a, 438, 428, 448, c, 5, 5, c == P)
        txt(xx + 17, 444, label, 18, K, 400, "start")
    f.save("Figure-6" + panel + ".svg")
