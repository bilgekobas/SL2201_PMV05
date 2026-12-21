"""Cross-check sex effects, multiplicity adjustments and descriptive splits."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gamma
from paper import load, phys

root = Path(__file__).parent.parent / "results"
levels = pd.read_csv(root / "sex_adjusted_levels.csv")
tests = pd.read_csv(root / "sex_contrasts.csv")
joint = pd.read_csv(root / "sex_omnibus.csv")
paired = pd.read_csv(root / "paired_subgroups.csv")
assert tests.groupby("family").size().to_dict() == {
    "Overall": 3,
    "Within": 12,
    "Interaction": 18,
}
assert len(levels) == 24 and len(joint) == 3 and len(paired) == 90
for _, rows in tests.groupby("family"):
    sort = rows.sort_values("p")
    adjusted = np.maximum.accumulate(sort.p.to_numpy() * np.arange(len(sort), 0, -1))
    np.testing.assert_allclose(np.minimum(adjusted, 1), sort.holm)
d, _, _ = load()
for key in list(phys)[:3]:
    outcome = phys[key]
    log = key == "eda_tonic"
    z = levels[levels.outcome == outcome].pivot(
        index="scenario", columns="sex", values="estimate"
    )
    raw = d.pivot_table(
        index=["part-id", "sex"],
        columns="scenario",
        values=key,
        aggfunc=lambda x: np.log(x).mean() if log else x.mean(),
    )
    delta = np.log(z.Men / z.Women) if log else z.Men - z.Women
    for r in tests[tests.outcome == outcome].itertuples():
        if r.family == "Overall":
            x = raw.mean(axis=1)
            effect = delta.mean()
        elif r.family == "Within":
            x = raw[r.contrast]
            effect = delta[r.contrast]
        else:
            a, b = r.contrast.split(" vs ")
            x = raw[a] - raw[b]
            effect = delta[a] - delta[b]
        np.testing.assert_allclose(
            np.exp(effect) if log else effect, r.estimate, atol=1e-8
        )
        f, m = x.xs("F", level="sex"), x.xs("M", level="sex")
        sd = np.sqrt((4 * f.var() + 5 * m.var()) / 9)
        np.testing.assert_allclose(
            r.g, (m.mean() - f.mean()) / sd * gamma(4.5) / gamma(4) / np.sqrt(4.5)
        )
        assert r.low <= r.estimate <= r.high and r.g_low <= r.g <= r.g_high
print("Verified all sex contrasts and independent-groups effect sizes.")
