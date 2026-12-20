from pathlib import Path
import math, csv
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent


def read(name):
    with (root / "results" / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


S = 3
ink = "#172c3c"
muted = "#465f70"
teal = "#007569"
red = "#b43c28"
grid = "#c9d6dd"


def font(n, b=False):
    for path in (
        ("arialbd.ttf" if b else "arial.ttf"),
        ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf"),
    ):
        try:
            return ImageFont.truetype(path, n * S)
        except OSError:
            pass
    raise RuntimeError("Install Arial or DejaVu Sans")


def txt(x, y, t, n=19, c=ink, b=False, a="lm"):
    D.text((x * S, y * S), t, font=font(n, b), anchor=a, fill=c)


def line(x, y, r, z, c=grid, w=1):
    D.line((x * S, y * S, r * S, z * S), fill=c, width=w * S)


def point(x, y, c):
    D.ellipse(((x - 5) * S, (y - 5) * S, (x + 5) * S, (y + 5) * S), fill=c)


def start(h):
    global D, I
    I = Image.new("RGB", (1040 * S, h * S), "white")
    D = ImageDraw.Draw(I)


def save(n):
    I.save(root / "results" / ("Figure_" + str(n) + ".png"), dpi=(500, 500))


names = ["Wrist skin temperature (°C)", "Tonic EDA", "Heart rate (bpm)", "RMSSD"]
labels = ["Wrist temperature", "Tonic EDA", "Heart rate", "RMSSD"]
pairs = ["T2 − T1", "T3 − T1", "T4 − T1", "T4 − T2"]
start(775)
txt(12, 21, "Paired Hedges’ g", 24, ink, True)
txt(288, 21, "n", 19, muted, True)
txt(1015, 21, "g  [95% CI]", 20, ink, True, "rm")


def fx(x):
    return 536 + 124 * x


for k in [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]:
    line(fx(k), 52, fx(k), 724, muted if k == 0 else grid)
    txt(fx(k), 750, str(k).replace("-", "−"), 17, muted, a="mm")
for j, name in enumerate(names):
    y = 62 + j * 167
    txt(12, y, labels[j], 21, ink, True)
    for i, pair in enumerate(pairs):
        r = next(
            r
            for r in read("effect_sizes")
            if r["Outcome"] == name and r["Contrast"] == pair
        )
        v, l, h = [float(r[k]) for k in ("Paired g", "g 95% low", "g 95% high")]
        yy = y + 32 + i * 33
        c = red if i == 3 else teal
        txt(40, yy, pair, 19, c)
        txt(293, yy, r["n"], 18, ink, a="mm")
        line(fx(l), yy, fx(h), yy, c, 3)
        point(fx(v), yy, c)
        txt(1024, yy, f"{v:.2f}  [{l:.2f}, {h:.2f}]".replace("-", "−"), 18, ink, a="rm")
save(4)
start(545)
for j, (key, label, ticks) in enumerate(
    [
        (
            "skin-temp-wrist-smooth",
            "Wrist temperature (°C)",
            [-1.5, -1, -0.5, 0, 0.5, 1, 1.5],
        ),
        ("eda_tonic", "Tonic EDA (ratio)", [0.25, 0.5, 1, 2, 4]),
    ]
):
    x0 = 78 + 510 * j
    txt(x0 - 42, 30, label, 22, ink, True)
    tr = math.log if j else float

    def fy(v):
        return 436 - 338 * (tr(v) - tr(ticks[0])) / (tr(ticks[-1]) - tr(ticks[0]))

    for v in ticks:
        line(x0, fy(v), x0 + 412, fy(v), muted if v == j else grid)
        txt(x0 - 14, fy(v), str(v).replace("-", "−"), 18, muted, a="rm")
    for i, (p, c) in enumerate(zip(pairs, [teal, "#4664ae", "#855090", red])):
        txt(x0 + i * 108, 65, p.replace(" − ", " / " if j else " − "), 17, c, True)
        a = []
        for t in range(0, 180, 30):
            r = next(
                r
                for r in read("categorical")
                if r["Signal"] == key
                and r["Contrast"] == p
                and r["Period"] == "Pooled"
                and int(r["Bin start"]) == t
            )
            x = x0 + 16 + 76 * t / 30 + (i - 1.5) * 7
            v, l, h = [float(r[k]) for k in ("Estimate", "CI low", "CI high")]
            assert ticks[0] <= l <= h <= ticks[-1], (key, p, l, h)
            if i == 0:
                txt(x0 + 16 + 76 * t / 30, 463, str(t), 18, muted, a="mm")
            if a:
                line(*a, x, fy(v), c, 2)
            if t:
                line(x, fy(l), x, fy(h), c, 2)
            point(x, fy(v), c)
            a = [x, fy(v)]
    txt(x0 + 206, 510, "Start of 30-minute interval (min)", 19, ink, a="mm")
save(5)
start(570)
for j, name in enumerate(names):
    left = 82 + (j % 2) * 515
    top = 28 + (j // 2) * 285
    vals = [
        r
        for r in read("session_contrasts")
        if r["Outcome"] == name and r["Comparison"] == "Time within scenario"
    ]
    tx = math.log if j % 2 else float
    txt(
        left - 50,
        top,
        labels[j] + [" (°C)", " (ratio)", " (bpm)", " (ratio)"][j],
        21,
        ink,
        True,
    )
    ticks = [
        [-0.5, 0, 0.5, 1],
        [0.5, 1, 2, 4],
        [-5, 0, 5, 10, 15],
        [0.4, 0.6, 0.8, 1, 1.4],
    ][j]

    def gx(v):
        return left + 390 * (tx(v) - tx(ticks[0])) / (tx(ticks[-1]) - tx(ticks[0]))

    for t in ticks:
        line(gx(t), top + 28, gx(t), top + 190, muted if t == j % 2 else grid)
        txt(gx(t), top + 212, str(t).replace("-", "−"), 18, muted, a="mm")
    for i, r in enumerate(vals):
        v, l, h = [float(r[k]) for k in ("Model estimate", "95% CI low", "95% CI high")]
        assert ticks[0] <= l <= h <= ticks[-1], (name, l, h)
        y = top + 48 + 41 * i
        txt(left - 50, y, r["Contrast"])
        line(gx(l), y, gx(h), y, teal, 3)
        point(gx(v), y, teal)
save(6)
