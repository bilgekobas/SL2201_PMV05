"""Paper figures and companion tables. Run after paper.py."""

from itertools import combinations

from paper import a, load, np, out, pd, pers, phys, product, save, sc, votes
from scipy.stats import ttest_ind

d, q, fr = load()
fr["hr-clean"] = fr.device
keys = list(phys)[:3]
g = a.module(16).g
g.OUT = out / "figures"
g.OUT.mkdir(exist_ok=True)


def read(k):
    return pd.read_csv(out / (k + ".csv"))


model = read("session_contrasts")
pa = read("session_effects")
results = model.merge(
    pa, on=["Family", "Outcome", "Comparison", "Contrast"], how="left"
)
save(results, "all_contrasts")
cat = read("categorical")
bins = read("paired_bins_15")
pairs = [r + " − " + l for l, r in combinations(sc, 2)]
blue = "#176a91"
pink = "#e91858"
ink = "#182d38"
grey = "#526977"
grid = "#d9e3e9"
colors = [ink, blue, "#a16a08", pink]
names = [
    "Wrist temperature (°C)",
    "Tonic EDA (µS)",
    "Empatica heart rate (bpm)",
    "Pulse RMSSD (ms)",
]


def head(title, sub, h, w=1200):
    global f
    f = g.Figure(w, h)
    f.text(30, 40, title, 28, ink, 700)
    f.text(30, 74, sub, 17, grey)


def text(x, y, t, z=16, c=ink, b=400):
    f.text(x, y, t, z, c, b, "middle")


def rect(x, y, w, h, c):
    f.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')


def axis(x, top, w, h, ts, ref=None):
    def y(v):
        return top + h - h * (v - ts[0]) / (ts[-1] - ts[0])

    for t in ts:
        f.line(x, y(t), x + w, y(t), grey if t == ref else grid, 1.3)
        f.text(x - 10, y(t) + 5, f"{t:g}", 15, ink, anchor="end")
    return y


def ticks(v):
    l, h = np.nanmin(v), np.nanmax(v)
    s = next(
        j
        for i in range(-4, 5)
        for j in np.array([1, 2, 2.5, 5]) * 10.0**i
        if (h - l) / j < 5.4
    )
    return np.arange(np.floor(l / s), np.ceil(h / s) + 1) * s


def flag(row):
    p = row["Model Holm p"]
    v = row["Paired g"]
    if p <= 0.1 or abs(v) >= 0.5:
        return f"g {v:+.2f}   p {p:.3f}".replace("p 0.000", "p <0.001")
    return ""


def legend():
    for j, s in enumerate(sc):
        x = 40 + j * 143
        f.line(x, 108, x + 39, 108, colors[j], 3)
        f.dot(x + 20, 108, colors[j], j % 2, r=5)
        f.text(x + 53, 114, s, 17, colors[j], 700)


def box(x, y, vs, c):
    lo, q1, med, q3, hi = np.percentile(vs, [0, 25, 50, 75, 100])
    f.line(x, y(lo), x, y(hi), c, 2)
    for v in [lo, hi]:
        f.line(x - 9, y(v), x + 9, y(v), c, 2)
    rect(x - 17, y(q3), 34, max(1, y(q1) - y(q3)), c)
    f.line(x - 20, y(med), x + 20, y(med), pink if c != pink else ink, 4)


def pooled():
    head(
        "Physiological levels across configurations",
        "Dots show participant averages over both periods. Open circles show adjusted levels with pointwise 95% CIs.",
        1110,
    )
    for i, k in enumerate(keys):
        top = 119 + i * 322
        f.text(32, top, chr(65 + i) + "    " + names[i], 20, ink, 700)
        mat = d.pivot(index="part-id", columns=["scenario", "cluster"], values=k)
        if i == 1:
            mat = np.log(mat)
        u = mat.T.groupby(level=0).mean().T.to_numpy()
        if i == 1:
            u = np.exp(u)
        fit = np.array(list(a.module(14).group_estimates(d, k, True).values()))
        y = axis(88, top + 26, 608, 211, ticks(np.r_[u.flatten(), fit.flatten()]))
        for off, vs in zip(np.linspace(-19, 19, 11), u):
            for j, v in enumerate(vs):
                x = 158 + 154 * j + off
                if j:
                    f.line(x - 154, y(vs[j - 1]), x, y(v), "#c4d6df")
        for j, s in enumerate(sc):
            x = 158 + j * 154
            for off, v in zip(np.linspace(-19, 19, 11), u[:, j]):
                f.dot(x + off, y(v), colors[j], r=3.6)
            v, l, h = fit[j]
            f.line(x + 33, y(l), x + 33, y(h), ink, 3)
            f.dot(x + 33, y(v), ink, True, 6)
            text(x + 10, top + 264, s, 17, colors[j], 700)
        f.text(
            748, top + 41, "Selected pairs     ·     paired g and Holm p", 17, blue, 700
        )
        y0 = top + 83
        for _, row in results[
            (results.Outcome == phys[k]) & (results.Comparison == "Scenario")
        ].iterrows():
            if flag(row):
                f.text(750, y0, row.Contrast, 17, ink, 700)
                f.text(864, y0, flag(row), 17)
                y0 += 34
        if y0 == top + 83:
            f.text(750, y0, "No pair met the display rule.", 17, grey)
    f.text(
        32,
        1081,
        "Display rule for all pairs     |g| ≥ 0.50 or Holm p ≤ 0.10. EDA uses geometric means. All 11 participants contributed.",
        17,
        grey,
    )
    f.save("Physiology.svg")


def levelplot():
    head(
        "Morning and afternoon levels by sex",
        "Female and male points show paired group averages. Statistics below each configuration compare afternoon with morning across both sexes.",
        965,
    )
    for j, (se, col) in enumerate(zip(["Female", "Male"], [ink, pink])):
        f.dot(44 + 155 * j, 108, col, r=5)
        f.text(59 + 155 * j, 114, se, 17, col, 700)
    lev = []
    for i, k in enumerate(keys):
        top = 157 + 254 * i
        f.text(32, top, chr(65 + i) + "    " + names[i], 20, ink, 700)
        ts = [np.arange(33.5, 36, 0.5), np.arange(0, 7), np.arange(65, 86, 5)][i]
        y = axis(80, top + 21, 1080, 135, ts)
        for j, s in enumerate(sc):
            x = 215 + j * 270
            if j:
                f.line(x - 135, top + 20, x - 135, top + 220, grid)
            for se, col in zip("FM", [ink, pink]):
                sub = (
                    d[(d.sex == se) & (d.scenario == s)]
                    .pivot(index="part-id", columns="cluster", values=k)[pers]
                    .dropna()
                )
                v = np.exp(np.log(sub).mean()).values if i == 1 else sub.mean().values
                lev.append([k, s, se, len(sub), *v])
                assert min(v) >= ts[0] and max(v) <= ts[-1]
                f.line(x - 56, y(v[0]), x + 56, y(v[1]), col, 2.6)
                for h, val in enumerate(v):
                    f.dot(x - 56 + 112 * h, y(val), col, bool(h), 5)
            for dx, lab in [(-56, "AM"), (0, s), (56, "PM")]:
                text(x + dx, top + 181, lab, 16, ink, 700 if not dx else 400)
            row = results[
                (results.Outcome == phys[k])
                & (results.Comparison == "Time within scenario")
                & (results.Contrast == s)
            ].iloc[0]
            text(x, top + 208, flag(row), 16, blue, 700)
    save(
        pd.DataFrame(lev, columns=["key", "scenario", "sex", "n", "morning", "afternoon"]),
        "sex_levels",
    )
    f.text(
        32,
        938,
        "Five women and six men per configuration. EDA uses geometric means. Labels show |g| ≥ 0.50 or Holm p ≤ 0.10.",
        17,
        grey,
    )
    f.save("Periods.svg")


def voting():
    head(
        "Thermal votes across all sessions",
        "All 83 responses from 11 people. Boxes show quartiles, horizontal marks show medians and whiskers show the observed range.",
        684,
    )
    summary = []
    for i, k in enumerate(votes):
        x = 67 + 393 * i
        text(
            x + 155,
            128,
            ["Thermal sensation", "Thermal comfort", "Thermal preference"][i],
            21,
            ink,
            700,
        )
        text(
            x + 155,
            160,
            [
                "−3 cold   /   +3 hot",
                "0 comfortable   /   4 extremely uncomfortable",
                "−3 much cooler   /   +3 much warmer",
            ][i],
            15,
            grey,
        )
        y = axis(x, 199, 308, 232, range(5) if i == 1 else range(-3, 4), 0)
        for j, s in enumerate(sc):
            vs = q.loc[q.scenario == s, k]
            xx = x + 38 + j * 77
            box(xx, y, vs, colors[j])
            text(xx, 460, s, 16, colors[j], 700)
            text(xx, 485, "n = " + str(len(vs)), 15, grey)
            for v, n in vs.value_counts().items():
                summary.append([k, s, v, n])
        sub = model[
            (model.Outcome == votes[k])
            & (model.Comparison == "Scenario")
            & (model["Model Holm p"] <= 0.10)
        ]
        if not len(sub):
            text(x + 155, 539, "No scenario pair with Holm p ≤ 0.10", 16, grey)
        for j, (_, r) in enumerate(sub.iterrows()):
            text(
                x + 155,
                531 + j * 32,
                f"{r.Contrast}    OR {r['Model estimate']:.3f}    p {r['Model Holm p']:.3f}",
                16,
                blue,
                700,
            )
        r = model[
            (model.Outcome == votes[k]) & (model.Comparison == "Time across scenarios")
        ].iloc[0]
        text(
            x + 155,
            606,
            f"PM vs AM    OR {r['Model estimate']:.2f}    p {r['Model Holm p']:.3f}",
            16,
            ink,
            700,
        )
    f.text(
        30,
        657,
        "Odds ratios refer to higher categories. Holm adjustment covers 18 scenario tests and three separate period tests.",
        17,
        grey,
    )
    save(
        pd.DataFrame(summary, columns=["vote", "scenario", "score", "count"]),
        "vote_counts",
    )
    f.save("Votes.svg")


pooled()
levelplot()
voting()
starts = list(range(0, 180, 15))


def curves(period, file):
    head(
        "Change over three hours   /   " + period,
        "Model estimates and pointwise 95% CIs relative to minutes 0–14. The horizontal axis gives each 15-minute interval’s start.",
        1540,
    )
    legend()
    f.text(
        600,
        114,
        "Rows below each plot show paired g for scenario differences in change.",
        16,
        grey,
    )
    for i, k in enumerate(keys):
        top = 163 + i * 440
        title = [
            "Wrist temperature change (°C)",
            "Tonic EDA ratio",
            "Heart rate change (bpm)",
        ][i]
        f.text(31, top, chr(65 + i) + "    " + title, 21, ink, 700)
        u = cat[
            (cat.Signal == k)
            & (cat.Period == period)
            & (cat.Comparison == "Within-session change")
        ]
        y = axis(
            90, top + 22, 1060, 162, ticks(u[["CI low", "CI high"]].values), int(i == 1)
        )
        v = bins[
            (bins.Outcome == phys[k])
            & (
                bins.Time
                == ("Available times averaged" if period == "Pooled" else period)
            )
        ]
        for j, s in enumerate(sc):
            for r in u[u.Contrast == s].itertuples(index=False, name=None):
                minute, val, lo, hi, p = r[3], r[5], r[6], r[7], r[10]
                x = 114 + minute * 6 + (j - 1.5) * 7
                if minute:
                    f.line(px, py, x, y(val), colors[j], 2.2)
                    f.line(x, y(lo), x, y(hi), colors[j], 1.6)
                f.dot(x, y(val), colors[j], j % 2, 3.8)
                px, py = x, y(val)
        for b in starts:
            text(114 + b * 6, top + 210, b, 16, grey, 700)
        for j, pair in enumerate(pairs):
            h = top + 245 + 26 * j
            if j % 2 == 0:
                rect(23, h - 18, 1144, 24, "#edf3f6")
            f.text(34, h, pair, 15, ink, 700)
            for _, r in v[v.Contrast == pair].iterrows():
                val = r["Paired g"]
                if abs(val) >= 0.5:
                    text(
                        114 + r.Start * 6,
                        h,
                        f"{val:+.2f}",
                        16,
                        pink if abs(val) >= 0.8 else blue,
                        700,
                    )
        assert (
            cat[
                (cat.Signal == k)
                & (cat.Period == period)
                & (cat.Comparison == "Difference in changes")
            ].Holm.min()
            > 0.10
        )
    f.text(
        32,
        1465,
        "Signed g appears for |g| ≥ 0.50. Pink marks |g| ≥ 0.80. No scenario difference in change had Holm p ≤ 0.10 in this panel set.",
        16,
        grey,
    )
    f.text(
        32,
        1497,
        "The separate period interaction for T4 vs T2 wrist change at 120–134 min was −1.75 °C (Holm p = 0.048).",
        16,
        grey,
    )
    f.save(file + ".svg")


for phase in ["Pooled", *pers]:
    curves(phase, "Changes-" + phase)


def bysex():
    b = fr.assign(bin=(fr["time-elapsed"] // 15).astype(int) * 15).groupby(
        a.key + ["bin"]
    )[keys]
    z = b.median().where(b.count() >= 5).unstack("bin")
    sex = d.groupby("part-id").sex.first()
    records = []
    for i, k in enumerate(keys):
        head(
            [
                "Wrist temperature change (°C)",
                "Tonic EDA ratio",
                "Heart rate change (bpm)",
            ][i]
            + "   /   by sex",
            "Participant changes from minutes 0–14. Each point uses available pairs of intervals within a person. Counts vary across intervals.",
            1000,
        )
        legend()
        sub = z[k]
        if i == 1:
            sub = np.log(sub)
        delta = sub.sub(sub[0], axis=0)
        for se, h, s in product("FM", pers, sc):
            m = delta.xs((s, h), level=["scenario", "cluster"])
            m = m[m.index.map(sex) == se]
            for j in starts:
                x = m[j].dropna()
                records.append(
                    [k, se, h, s, j, len(x), np.exp(x.mean()) if i == 1 else x.mean()]
                )
        rv = pd.DataFrame(
            records, columns=["key", "sex", "period", "scenario", "minute", "n", "change"]
        )
        rv = rv[rv.key == k]
        ts = ticks(rv.change)
        for j, (se, h) in enumerate(product("FM", pers)):
            x = 81 + j % 2 * 590
            top = 163 + j // 2 * 391
            text(
                x + 233,
                top,
                ("Female" if se == "F" else "Male") + "    /    " + h,
                20,
                ink,
                700,
            )
            y = axis(x, top + 53, 484, 186, ts, int(i == 1))
            for l, s in enumerate(sc):
                v = rv[(rv.sex == se) & (rv.period == h) & (rv.scenario == s)]
                text(
                    x + 56 + 120 * l,
                    top + 31,
                    f"{s}   n {v.n.min()}–{v.n.max()}",
                    14,
                    colors[l],
                    700,
                )
                for r in v.itertuples():
                    xx = x + 10 + 2.8 * r.minute
                    if r.minute and np.isfinite(r.change + last):
                        f.line(px, y(last), xx, y(r.change), colors[l], 2.3)
                    if np.isfinite(r.change):
                        f.dot(xx, y(r.change), colors[l], l % 2, 3.6)
                    last = r.change
                    px = xx
                    if not l:
                        text(xx, top + 263, r.minute, 13, grey)
            v = bins[
                (bins.Outcome == phys[k])
                & (bins.Time == h)
                & (bins.Start == 165)
                & (bins["Paired g"].abs() >= 0.5)
            ]
            text(
                x + 234,
                top + 297,
                "Final interval   /   paired g across both sexes",
                15,
                grey,
                700,
            )
            flags = [
                r.Contrast + "  " + format(r["Paired g"], "+.2f")
                for _, r in v.iterrows()
            ]
            for a1 in range(0, len(flags), 3):
                text(
                    x + 234,
                    top + 322 + 23 * (a1 // 3),
                    "      ".join(flags[a1 : a1 + 3]),
                    15,
                    blue,
                    700,
                )
        f.text(
            32,
            949,
            "No sex-specific tests. Final interval labels show |g| ≥ 0.50 for all matched participants. See the period plots for every interval.",
            16,
            grey,
        )
        f.text(
            32,
            976,
            "The horizontal axis gives elapsed minutes. Each point requires at least five valid starts in both the reference and current interval.",
            16,
            grey,
        )
        f.save("Split-" + str(i) + ".svg")
    save(
        pd.DataFrame(
            records, columns=["key", "sex", "period", "scenario", "minute", "n", "change"]
        ),
        "sex_trajectories",
    )


bysex()
u = d.assign(log_eda=np.log(d.eda_tonic)).groupby(["sex", "part-id"]).log_eda.mean()
ci = ttest_ind(u["M"], u["F"], equal_var=False).confidence_interval()
save(
    pd.DataFrame(
        [
            [
                np.exp(u["F"].mean()),
                np.exp(u["M"].mean()),
                np.exp(u["M"].mean() - u["F"].mean()),
                *np.exp(ci),
            ]
        ],
        columns=["female", "male", "ratio", "low", "high"],
    ),
    "sex_eda",
)
head(
    "Achieved exposure by configuration",
    "Each point represents one session median. Long horizontal marks indicate the median across 22 sessions.",
    547,
)
src = a.here / "results"
ex = pd.read_csv(src / "session_contrasts.csv").merge(
    pd.read_csv(src / "session_effects.csv"),
    on=["Family", "Outcome", "Comparison", "Contrast"],
)
for i, (k, name) in enumerate([("pmv", "PMV"), ("SET_C", "SET (°C)")]):
    x = 80 + 584 * i
    text(x + 231, 126, name, 21, ink, 700)
    y = axis(x, 152, 456, 197, ticks(d[k].values))
    if i == 0:
        f.line(x, y(0.5), x + 456, y(0.5), grey, 1.3, "4 4")
    for j, s in enumerate(sc):
        xx = x + 57 + 114 * j
        vals = d.loc[d.scenario == s, k]
        for off, val in zip(
            np.random.default_rng(42).permutation(np.linspace(-28, 28, len(vals))), vals
        ):
            f.dot(xx + off, y(val), colors[j], r=3.6)
        f.line(xx - 34, y(vals.median()), xx + 34, y(vals.median()), ink, 3)
        text(xx, 380, s, 16, colors[j], 700)
    flags = [
        row.Contrast + "    " + flag(row)
        for _, row in ex[
            (ex.Outcome == name) & (ex.Comparison == "Scenario")
        ].iterrows()
        if flag(row)
    ]
    for j, st in enumerate(flags or ["No pair met the display rule."]):
        text(x + 227, 414 + 22 * j, st, 16, blue, 700)
f.save("Exposure.svg")
head(
    "Schedule of one office visit",
    "Arrival at approximately 09:00. Both exposures used the same configuration.",
    213,
)
for x, w, t, info, col in [
    (32, 240, "Setup and rest", "30 minutes", ink),
    (272, 332, "Morning", "3 hours", blue),
    (604, 230, "Lunch", "90 minutes", ink),
    (834, 330, "Afternoon", "3 hours", pink),
]:
    rect(x, 103, w - 8, 6, col)
    f.text(x, 144, t, 20, col, 700)
    f.text(x, 177, info, 17, grey)
f.save("Schedule.svg")
# Additional responses are pooled descriptively. Exact participant sign flips for ordered scores.
import itertools

q["accept"] = 5 - q["thermal-acceptability"]
extra = ["accept", "kss-aachen", "sweating"]
rr = []
counts = []
for k in extra:
    t = q.set_index(a.key)[k].unstack(["scenario", "cluster"])
    for l, r in combinations(sc, 2):
        u = np.sign(t[r] - t[l]).mean(axis=1).dropna().to_numpy()
        p = (
            np.abs(np.array(list(itertools.product([-1, 1], repeat=len(u)))) @ u)
            >= abs(u.sum()) - 1e-8
        ).mean()
        rr.append([k, r + " − " + l, len(u), u.mean(), p])
tab = pd.DataFrame(rr, columns=["key", "pair", "n", "net", "p"])
tab["holm"] = a.paired.holm(tab.p)
save(tab, "additional_votes")
head(
    "Additional endpoint ratings",
    "All 83 responses. Boxes show quartiles and medians. Whiskers extend to the lowest and highest observed responses.",
    610,
)
for i, k in enumerate(extra):
    x = 68 + i * 394
    text(
        x + 155,
        128,
        ["Thermal acceptability", "Sleepiness (Aachen KSS)", "Sweating"][i],
        21,
        ink,
        700,
    )
    text(
        x + 155,
        161,
        [
            "1 clearly unacceptable to 4 clearly acceptable",
            "1 extremely alert to 10 extremely sleepy",
            "0 none to 3 yes",
        ][i],
        15,
        grey,
    )
    y = axis(x, 195, 308, 231, [range(1, 5), range(1, 11), range(4)][i])
    for j, s in enumerate(sc):
        vs = q.loc[q.scenario == s, k]
        xx = x + 38 + j * 77
        box(xx, y, vs, colors[j])
        text(xx, 456, s, 16, colors[j], 700)
        text(xx, 481, "n = " + str(len(vs)), 15, grey)
        for v, n in vs.value_counts().items():
            counts.append([k, s, v, n])
    flags = [
        f"{r.pair}   net {r.net:+.2f}   p {r.holm:.3f}"
        for r in tab[tab.key == k].itertuples()
        if r.holm <= 0.10
    ]
    for j, t in enumerate(flags or ["No pair with Holm p ≤ 0.10"]):
        text(x + 155, 518 + j * 23, t, 16, blue, 700)
save(
    pd.DataFrame(counts, columns=["vote", "scenario", "category", "n"]),
    "additional_counts",
)
f.save("Additional.svg")
sat = [
    "lighting-satisfaction",
    "thermal-satisfaction",
    "iaq-satisfaction",
    "acoustic-satisfaction",
    "overall-satisfaction",
    "shivering",
]
head(
    "Indoor satisfaction and shivering",
    "All 83 responses. Scales run from 1 to 101 for satisfaction and 0 to 3 for shivering. Boxes show quartiles, medians and ranges.",
    852,
)
rr = []
sums = []
for i, k in enumerate(sat):
    t = q.set_index(a.key)[k].unstack(["scenario", "cluster"])
    for l, r in combinations(sc, 2):
        u = np.sign(t[r] - t[l]).mean(axis=1).dropna().to_numpy()
        p = (
            np.abs(np.array(list(itertools.product([-1, 1], repeat=len(u)))) @ u)
            >= abs(u.sum()) - 1e-8
        ).mean()
        rr.append([k, r + " − " + l, len(u), u.mean(), p])
satstats = pd.DataFrame(rr, columns=["key", "pair", "n", "net", "p"])
satstats["holm"] = a.paired.holm(satstats.p)
save(satstats, "context_pairs")
for i, k in enumerate(sat):
    x = 68 + i % 3 * 394
    top = 128 + i // 3 * 356
    text(
        x + 155,
        top,
        [
            "Lighting",
            "Thermal conditions",
            "Air quality",
            "Acoustics",
            "Overall satisfaction",
            "Shivering",
        ][i],
        21,
        ink,
        700,
    )
    y = axis(x, top + 32, 308, 172, range(4) if i == 5 else [1, 26, 51, 76, 101])
    for j, s in enumerate(sc):
        vs = q.loc[q.scenario == s, k]
        xx = x + 38 + j * 77
        box(xx, y, vs, colors[j])
        text(xx, top + 231, s, 16, colors[j], 700)
        text(xx, top + 255, "n = " + str(len(vs)), 15, grey)
        sums.append([k, s, len(vs), *np.percentile(vs, [0, 25, 50, 75, 100])])
    flags = [
        f"{r.pair}   net {r.net:+.2f}   p {r.holm:.3f}"
        for r in satstats[satstats.key == k].itertuples()
        if r.holm <= 0.10
    ]
    for j, t in enumerate(flags or ["No pair with Holm p ≤ 0.10"]):
        text(x + 155, top + 285 + j * 23, t, 16, blue, 700)
save(
    pd.DataFrame(sums, columns=["vote", "scenario", "n", "min", "q1", "median", "q3", "max"]),
    "context_summary",
)
f.save("Context.svg")
