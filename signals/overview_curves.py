"""Aggregate eligible session bins for the offline and hosted overview."""

from itertools import product

import numpy as np
import pandas as pd


def trajectories(minutes, dest):
    keys = ["scenario", "part-id", "sex", "cluster"]
    signals = ["skin-temp-wrist-smooth", "eda_us", "hr-clean"]
    frame = minutes[keys + ["time-elapsed", signals[0], "eda_tonic", "device"]].rename(
        columns={"eda_tonic": "eda_us", "device": "hr-clean"}
    )
    parts = []
    for width in (30, 15):
        grouped = frame.groupby(
            keys + [((frame["time-elapsed"] // width) * width).rename("start")]
        )[signals]
        med = grouped.median().where(grouped.count() >= width // 3)
        base = med.xs(0, level="start").reindex(med.index.droplevel("start"))
        delta = med - base.to_numpy()
        long = pd.concat([med, delta], axis=1, keys=["level", "change"])
        for period, sex in product(["", "Morning", "Afternoon"], ["", "F", "M"]):
            sub = long
            for name, value in [("cluster", period), ("sex", sex)]:
                if value:
                    sub = sub.xs(value, level=name)
            people = sub.groupby(["scenario", "part-id", "start"]).mean()
            groups = people.groupby(["scenario", "start"])
            for i, signal in enumerate(signals):
                d = pd.DataFrame()
                for metric in ["level", "change"]:
                    col = (metric, signal)
                    d[metric] = groups.mean()[col]
                    d[metric + "_n"] = groups.count()[col]
                parts.append(
                    d.reset_index().assign(
                        period=period, sex=sex, width=width, signal=signal, index=i
                    )
                )
    result = pd.concat(parts, ignore_index=True)
    # Compare observed changes against the paired estimates, not model coefficients.
    for width in (15, 30):
        ref = pd.read_csv(dest / f"contrasts_{width}.csv")
        ref = ref[
            (ref.kind == "Within-session change")
            & (ref.period != "Afternoon minus morning")
        ]
        obs = result[(result.width == width) & (result.sex == "")].replace(
            {"period": {"": "Pooled"}}
        )
        check = ref.rename(columns={"contrast": "scenario"}).merge(
            obs, how="left", validate="1:1"
        )
        assert len(check) == 36 * 180 // width
        np.testing.assert_allclose(check.change_n, check.n)
        np.testing.assert_allclose(check.change, check.Estimate.fillna(0), atol=1e-8)
    ref = pd.read_csv(dest / "subgroups.csv").rename(columns={"minute": "start"})
    check = ref.merge(result[result.width == 30], how="left", validate="1:1")
    for key in ["level", "change"]:
        part = check[(check.signal == "eda_us") == (key == "level")]
        np.testing.assert_allclose(part[key], part["mean"], atol=1e-8)
        np.testing.assert_allclose(part[key + "_n"], part.n)
    return result[
        [
            "scenario",
            "period",
            "sex",
            "width",
            "index",
            "start",
            "level",
            "level_n",
            "change",
            "change_n",
        ]
    ].to_json(orient="values", double_precision=6)
