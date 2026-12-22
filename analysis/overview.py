"""Generate a self-contained explorer from the prepared public research data."""

from pathlib import Path

import pandas as pd
from overview_curves import trajectories
from paper import load

here = Path(__file__).parent
dest = here.parent / "results"
sessions, _, minutes = load()
minutes = minutes.join(sessions.groupby("part-id").sex.first(), on="part-id")
cols = [
    "scenario",
    "cluster",
    "sex",
    "pmv",
    "SET_C",
    "tdb",
    "top",
    "skin-temp-wrist-smooth",
    "eda_tonic",
    "device",
]
page = (here / "overview_template.html").read_text(encoding="utf8")
for df, extra, token, n in [
    (sessions, ["tsv", "tcv", "tpv"], "SESSIONDATA", 88),
    (minutes, ["time-elapsed"], "MINUTEDATA", 14579),
]:
    z = df[cols + extra]
    assert len(z) == n and z.shape[1] == 10 + len(extra)
    assert z.iloc[:, 3:7].notna().all().all()
    # Explicit column allowlist. No study IDs, absolute timestamps or visit dates.
    page = page.replace(
        token,
        z.sample(frac=1, random_state=33).to_json(orient="values", double_precision=6),
    )
page = page.replace("CURVEDATA", trajectories(minutes, dest))
early = pd.read_csv(dest / "baseline/common_contrasts.csv")
page = page.replace("BASELINEDATA", early.to_json(orient="records", double_precision=10))
models = pd.read_csv(dest / "table5.csv")
page = page.replace("MODELDATA", models.to_json(orient="records", double_precision=12))
serial = pd.read_csv(dest / "serial/results.csv")
arrows = []
for r in serial.itertuples():
    rho = f"{r.rho1:.3f}" if r.rho1 else "—"
    p = f"{r.p:.3f}" if r.p >= 0.001 else "&lt;0.001"
    f = (
        r.variance_component_delta
        / (
            1
            - pd.read_csv(dest / "serial/diagnostics.csv")
            .query("model == @r.model and fit == 'full'")
            .component_R2.iloc[0]
        )
    ) ** 0.5
    arrows.append(
        f"<tr><td>{r.model}</td><td>{rho}</td><td>{r.LR:.2f}</td><td>{p}</td><td>{r.variance_component_delta:.4f}</td><td>{f:.3f}</td></tr>"
    )
page = page.replace("ARROWS", "".join(arrows))
assert not any(
    x in page
    for x in ["SL2201_", "part-id", "SESSIONDATA", "MINUTEDATA", "MODELDATA", "ARROWS"]
)
(dest / "overview.html").write_text(page, encoding="utf8")
# Keep the offline download and the GitHub Pages entry point identical.
site = Path(__file__).resolve().parents[1] / "docs"
site.mkdir(exist_ok=True)
(site / "index.html").write_bytes((dest / "overview.html").read_bytes())
