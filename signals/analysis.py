"""Final signal analyses. Outputs are isolated from the archived reproduction."""

import os
import shutil
import sys
from importlib import import_module
from pathlib import Path

os.environ.update(
    OPENBLAS_NUM_THREADS="1", NUMBA_CPU_NAME="generic", PYTHONIOENCODING="utf-8"
)
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
repo = here.parent / "reproduction"
sys.path[:0] = [str(repo), str(repo / "Codes")]
import run

out = here / "results"
out.mkdir(exist_ok=True)
data = here / "work"
data.mkdir(exist_ok=True)
(repo / "Graphs/Reworked Results/Revised manuscript").mkdir(parents=True, exist_ok=True)


def module(num):
    return import_module(next((repo / "Codes").glob(f"{num:02d}_*.py")).stem)


m = module(11)
ar = m.trajectory
mixed = m.mixed
paired = m.paired
paired.DATA = data
key = paired.KEY
signals = {
    "skin-temp-wrist-smooth": "skin_c",
    "eda_tonic": "tonic_us",
    "hr-clean": "hr_bpm",
    "rmssd": "rmssd_ms",
    "lf/hf": "lf_hf",
}


def save(df, name):
    df.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")


def prepare():
    inputs = repo / "inputs"
    run.download_inputs(inputs)
    src = inputs / "00_SL2201_CombinedData.csv"
    dst = data / "SET_timeseries_with_SET.csv"
    run.prepare_timeseries(src, dst)
    shutil.copyfile(
        inputs / "00_SL2201_SubjectiveResponses.xlsx",
        data / "00_SL2201_SubjectiveResponses.xlsx",
    )
    a = pd.read_csv(dst, low_memory=False)
    old = pd.read_csv(src, low_memory=False)
    q = pd.read_csv(here / "processed.csv", index_col="row")
    assert q.index.equals(old.index)
    ix = old.index[old["break"].ne(1)]
    assert np.array_equal(old.loc[ix, "unix"].values, a.unix.values)
    for c, field in signals.items():
        a[c] = q.loc[ix, field].values
    a.to_csv(dst, index=False)
    raw, frames = ar.load(True)
    coverage = frames.groupby(key)[list(signals)].count().reset_index()
    save(coverage, "coverage")
    print(coverage.groupby("scenario")[list(signals)].sum())


def sessions():
    d, audit = m.load()
    s = d.set_index(key)
    visits = d.pivot_table(index="part-id", columns="scenario", values="order")
    for table, name in zip(
        m.analyze(d), ["pmv_models", "pmv_slopes", "pmv_diagnostics", "standardized"]
    ):
        save(table, name)
    vi = d[["part-id", "scenario", "order", "visit"]].drop_duplicates()
    for table, name in zip(
        mixed.analyze(s.drop(columns=["order", "visit"]), vi),
        ["session_contrasts", "session_diagnostics"],
    ):
        save(table, name)


def trajectory():
    _, frames = ar.load(True)
    ar.verify_whitening()
    groups = ar.FAMILIES
    records = []
    diagnostics = []
    coverage = []
    issues = []
    for family, items in groups.items():
        for k, label in items.items():
            ar.FAMILIES = {family: {k: label}}
            try:
                r, d, c, _ = ar.fit_all(frames)
            except ValueError as exc:
                if "design rank" not in str(exc):
                    raise
                issues.append([k, str(exc)])
                continue
            records.append(r)
            diagnostics.append(d)
            coverage.append(c)
    ar.FAMILIES = groups
    r = pd.concat(records, ignore_index=True)
    r["Holm p"] = r.groupby(["Family", "Comparison"]).p.transform(paired.holm)
    ix = r.Comparison.eq("Three-hour average")
    r.loc[ix, "Same-window median Holm p"] = (
        r[ix].groupby("Family")["Same-window median p"].transform(paired.holm)
    )
    save(r, "ar1")
    save(pd.concat(diagnostics), "ar1_diagnostics")
    save(pd.concat(coverage), "ar1_coverage")
    save(pd.DataFrame(issues, columns=["signal", "reason"]), "ar1_unavailable")


def interaction():
    _, frames = ar.load(True)
    mod = module(18)
    rows = []
    diags = []
    for step in (1, 5):
        for k in signals:
            d = frames[frames["time-elapsed"].mod(step) == 0]
            try:
                lev, sl, time, diag = mod.fit(d, k)
            except (AssertionError, ValueError) as e:
                if isinstance(e, ValueError) and "design rank" not in str(e):
                    raise
                diags.append(
                    dict(signal=k, step=step, unavailable=str(e) or "rank deficient")
                )
                continue
            diags.append(dict(signal=k, step=step, **diag))
            for name, group in [("level", lev), ("slope", sl), ("within", time)]:
                for label, *v in group:
                    for kind, triple in zip(
                        [
                            "pooled"
                            if name != "within"
                            else "afternoon minus morning level",
                            "morning",
                            "afternoon",
                            "interaction",
                        ],
                        v,
                    ):
                        rows.append([k, step, name, label, kind, *triple])
    save(
        pd.DataFrame(
            rows,
            columns=[
                "signal",
                "step",
                "effect",
                "contrast",
                "period",
                "estimate",
                "low",
                "high",
            ],
        ),
        "interaction",
    )
    save(pd.DataFrame(diags), "interaction_diagnostics")


def categorical():
    mod = module(26)
    _, mod.frames = ar.load(True)
    rows = []
    diags = []
    for k in signals:
        try:
            b, c, diag, d = mod.paired_response(k)
        except (AssertionError, ValueError) as e:
            if isinstance(e, ValueError) and "design rank" not in str(e):
                raise
            diags.append(dict(signal=k, unavailable=str(e) or "rank deficient"))
            continue
        diags.append(dict(signal=k, rows=len(d), **diag))
        rows.extend(mod.contrasts(k, b, c))
    save(
        pd.DataFrame(
            rows,
            columns=[
                "Signal",
                "Comparison",
                "Contrast",
                "Bin start",
                "Period",
                "Estimate",
                "CI low",
                "CI high",
                "Scale",
            ],
        ),
        "categorical",
    )
    save(pd.DataFrame(diags), "categorical_diagnostics")


def effects():
    d, _ = m.load()
    s = d.set_index(key)
    visits = d.pivot_table(index="part-id", columns="scenario", values="order")
    for table, name in zip(paired.describe(s, visits), ["paired", "summary"]):
        save(table, name)
    save(
        pd.crosstab(
            visits.stack().index.get_level_values(1), visits.stack()
        ).reset_index(),
        "visit_order",
    )
    _, frames = ar.load(True)
    mod = module(7)
    save(mod.session_effects(s), "session_effects")
    for width in (10, 30):
        save(mod.bin_effects(frames, width), "paired_bins_" + str(width))


def sensitivity():
    d, _ = m.load()
    _, frames = ar.load(True)
    mod = module(24)
    diag = module(23)
    diag.OUT = out
    import json

    (out / "exposure.json").write_text(
        json.dumps(diag.exposure(d), indent=2), encoding="utf8"
    )
    rows = []
    checks = []
    for k in signals:
        print(k, flush=True)
        g = d.dropna(subset=[k])
        x = np.array(
            [
                mixed.row(sc, p == "Afternoon", o, True)
                for sc, p, o in zip(g.scenario, g.cluster, g.order)
            ]
        )
        y = m.response_transform(k, g[k].to_numpy())
        person = g["part-id"].to_numpy()
        visit = g.visit.to_numpy()
        _, _, _, _, res, *_ = diag.session_fit(g, k)
        sd = pd.Series(res, index=g.scenario).groupby(level=0).std()
        check = dict(signal=k, **sd.to_dict())
        try:
            check["innovation_r"] = diag.ar_check(frames, k)[2]
        except ValueError as exc:
            if "design rank" not in str(exc):
                raise
            check["AR_unavailable"] = str(exc)
        checks.append(check)
        mask = g.order.to_numpy() != 1
        ind = np.delete(np.arange(x.shape[1]), 5)
        for variant in ["heterogeneous", "exclude_first"]:
            if variant == "heterogeneous":
                b, c, st, starts, gap = mod.hetero(
                    x, y, g.scenario.to_numpy(), person, visit
                )
                check["optimized_starts"] = starts
                check["objective_gap"] = gap
            else:
                xr = x[mask][:, ind]
                if np.linalg.matrix_rank(xr) < xr.shape[1]:
                    check["exclude_unavailable"] = "rank deficient"
                    continue
                b, c, _ = mixed.gaussian(xr, y[mask], person[mask], visit[mask])
            for kind, label, w in mixed.contrasts(True):
                if kind != "Scenario":
                    continue
                if variant == "exclude_first":
                    w = w[ind]
                z = w @ b
                h = mod.t.ppf(
                    0.975,
                    len(
                        np.unique(
                            person[mask] if variant == "exclude_first" else person
                        )
                    )
                    - 1,
                ) * np.sqrt(w @ c @ w)
                values = np.array([z, z - h, z + h])
                rows.append(
                    [
                        k,
                        variant,
                        label,
                        *(np.exp(values) if k in paired.LOG else values),
                    ]
                )
    save(
        pd.DataFrame(
            rows, columns=["signal", "variant", "contrast", "estimate", "low", "high"]
        ),
        "sensitivity",
    )
    save(pd.DataFrame(checks), "residual_checks")


def legacy():
    from baseline import run_models

    _, frames = ar.load(True)
    run_models(frames, out)


def plots():
    cat = module(26)
    g = cat.g
    g.OUT = out
    tab = pd.read_csv(out / "categorical.csv")
    for k, name, unit, *_ in cat.signals:
        d = tab[tab.Signal == k]
        if len(d):
            count = (
                pd.read_csv(out / "categorical_diagnostics.csv")
                .set_index("signal")
                .loc[k, "rows"]
            )
            cat.figure(k, name, unit, tab, int(count))
    df = pd.read_csv(out / "session_contrasts.csv")
    df = df[(df.Family == "Physiology") & (df.Comparison == "Scenario")]
    fig = g.Figure(1160, 1110)
    fig.text(44, 48, "Scenario contrasts after signal reprocessing", 28, weight=700)
    fig.text(
        44,
        78,
        "Session models adjusted for visit order and period. Intervals are pointwise. Holm adjustment covers 30 comparisons.",
        15,
    )
    for i, (label, d) in enumerate(df.groupby("Outcome", sort=False)):
        top = 120 + i * 193
        ratio = d["Model scale"].iloc[0] == "Ratio"
        tx = np.log if ratio else np.asarray
        span = (
            max(abs(tx(d["95% CI low"])).max(), abs(tx(d["95% CI high"])).max()) * 1.03
        )
        fig.text(44, top, label, 18, weight=700)
        fig.text(495, top, "Ratio 1" if ratio else "Difference 0", 13, anchor="middle")
        fig.text(800, top, "Estimate (95% CI)", 14, weight=700)
        fig.text(1100, top, "Holm p", 14, anchor="end")
        fig.line(495, top + 9, 495, top + 153, "#929da5", 1, "3 3")
        for j, (_, r) in enumerate(d.iterrows()):
            y = top + 26 + 24 * j
            est, l, h = r[["Model estimate", "95% CI low", "95% CI high"]].astype(float)
            x, xl, xh = 495 + 265 * tx([est, l, h]) / span
            fig.text(
                44, y + 4, r.Contrast.replace("−", "/") if ratio else r.Contrast, 14
            )
            fig.line(xl, y, xh, y, "#146c72", 2)
            fig.dot(x, y, "#146c72", r=4)
            fig.text(800, y + 4, f"{est:.2f} ({l:.2f}, {h:.2f})", 14)
            fig.text(1100, y + 4, f"{r['Model Holm p']:.3f}", 14, anchor="end")
    fig.text(
        44,
        1080,
        "Each panel uses its own scale. LF/HF has only 23 sessions and both estimated random intercept variances are zero.",
        14,
    )
    fig.save("scenario.svg")


def exploratory():
    # Period-specific sex comparisons with the same nested session structure.
    d, _ = m.load()
    sex = (
        pd.read_csv(data / "SET_timeseries_with_SET.csv").groupby("part-id").sex.first()
    )
    d = d.join(sex, on="part-id")
    rows = []
    for k in signals:
        g = d.dropna(subset=[k])
        for period in (False, True):

            def row(sc, h, order, male):
                base = mixed.row(sc, h, order, period)
                if not period:
                    base = base[:4]
                return np.r_[
                    base, male * (np.r_[base[:5], base[8:]] if period else base)
                ]

            x = np.array(
                [
                    row(sc, p == "Afternoon", o, int(se == "M"))
                    for sc, p, o, se in zip(g.scenario, g.cluster, g.order, g.sex)
                ]
            )
            if np.linalg.matrix_rank(x) < x.shape[1]:
                rows.append([k, period, "rank deficient", None, None, None, None])
                continue
            b, c, _ = mixed.gaussian(
                x,
                m.response_transform(k, g[k].to_numpy()),
                g["part-id"].to_numpy(),
                g.visit.to_numpy(),
            )
            for sc in paired.CONDITIONS:
                for h in range(2 if period else 1):
                    w = row(sc, h, 1, 1) - row(sc, h, 1, 0)
                    v = w @ b
                    width = mixed.t.ppf(0.975, g["part-id"].nunique() - 1) * np.sqrt(
                        w @ c @ w
                    )
                    z = np.array([v, v - width, v + width])
                    rows.append(
                        [
                            k,
                            period,
                            sc,
                            ("Morning", "Afternoon")[h] if period else "pooled",
                            *(np.exp(z) if k in paired.LOG else z),
                        ]
                    )
    save(
        pd.DataFrame(
            rows,
            columns=[
                "signal",
                "interaction",
                "scenario",
                "period",
                "male_vs_female",
                "low",
                "high",
            ],
        ),
        "exploratory_sex",
    )


if __name__ == "__main__":
    for task in sys.argv[1:] or [
        "prepare",
        "sessions",
        "effects",
        "trajectory",
        "interaction",
        "categorical",
        "sensitivity",
        "legacy",
        "exploratory",
        "plots",
    ]:
        if task not in (
            "prepare",
            "sessions",
            "effects",
            "trajectory",
            "interaction",
            "categorical",
            "sensitivity",
            "legacy",
            "exploratory",
            "plots",
        ):
            raise ValueError(task)
        print(task, flush=True)
        globals()[task]()
