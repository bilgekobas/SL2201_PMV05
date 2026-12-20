"""Verify the processed release against the original timeline and fitted outputs."""

from pathlib import Path
from xml.etree import ElementTree
import numpy as np
import pandas as pd
from preprocess import clean, summarize

here = Path(__file__).resolve().parent
r = here / "results"
q = pd.read_csv(here / "processed.csv", index_col="row")
a = pd.read_csv(
    here.parent / "reproduction/inputs/00_SL2201_CombinedData.csv", low_memory=False
)
assert len(q) == 20036 and q.index.equals(a.index)
previous = pd.read_csv(here / "previous_sample.csv").row
assert len(previous) == 464 and q.loc[previous, "rmssd_ms"].notna().all()
assert q.rmssd_ms.notna().equals(
    (q.rmssd_ms > 0)
    & (q.coverage_120 >= 0.85)
    & (q.device_coverage_120 >= 0.8)
    & (q.pairs_120 >= 100)
    & (q.gap_120 <= 10)
)
assert (q.loc[q.skin_c.notna(), "temp_n"] >= 216).all()
assert (q.loc[q.tonic_us.notna(), "eda_n"] >= 216).all()
assert (q.tonic_us.dropna() > 0).all()
test = np.full(1200, 33.0)
assert np.isclose(summarize(clean(test, 25, 40, 1, 0.1), 0, 0)[0], 33)
test[100:120] = 0
assert np.isnan(summarize(clean(test, 25, 40, 1, 0.1), 0, 0)[0])
keep = (
    (a.location == "Lab")
    & (a["lab-id"] == "SL")
    & (a["break"] != 1)
    & a["time-elapsed"].between(0, 179)
)
ix = a[keep].drop_duplicates(["part-id", "scenario", "cluster", "unix"]).index
assert len(ix) == 14878
cols = ["skin_c", "tonic_us", "hr_bpm", "rmssd_ms", "lf_hf"]
counts = q.loc[ix, cols].count().to_list()
assert counts == [14804, 14573, 1862, 512, 187]
coverage = pd.read_csv(r / "coverage.csv")
assert len(coverage) == 88 and coverage.iloc[:, 3:].sum().tolist() == counts
comp = []
for new, old in zip(
    cols, ["skin-temp-wrist-raw", "EDA_Tonic", "hr-raw", "rmssd", "lf/hf"]
):
    u = q.loc[ix, new]
    v = a.loc[ix, old]
    comp.append([new, old, (u - v).count(), (u - v).abs().median(), u.corr(v)])
pd.DataFrame(
    comp, columns=["metric", "archived", "shared", "median_abs_change", "correlation"]
).to_csv(r / "signal_comparison.csv", index=False)
models = pd.read_csv(r / "session_contrasts.csv")
sc = models[(models.Family == "Physiology") & (models.Comparison == "Scenario")]
assert len(sc) == 30 and sc["Model Holm p"].between(0, 1).all()
assert np.isclose(
    sc.loc[
        (sc.Outcome == "RMSSD") & (sc.Contrast == "T4 − T2"), "Model estimate"
    ].item(),
    0.95795,
    atol=0.001,
)
assert len(pd.read_csv(r / "categorical.csv")) == 480
assert len(pd.read_csv(r / "legacy_contrasts.csv")) == 60
for path in r.glob("*.svg"):
    ElementTree.parse(path)
print("Verified source rows, signal coverage, QC, scenario contrasts and SVG files.")
effects = pd.read_csv(r / "effect_sizes.csv")
assert len(effects) == 42 and not effects.duplicated(["Outcome", "Contrast"]).any()
assert (
    effects.loc[(effects.Family == "Questionnaire") | (effects.n < 3), "Paired g"]
    .isna()
    .all()
)
paired = effects.dropna(subset=["Paired g"])
assert len(paired) == 25
assert paired["Paired g"].between(paired["g 95% low"], paired["g 95% high"]).all()
cv = pd.read_csv(r / "participant_validation.csv")
assert (
    len(cv) == 7
    and cv.folds.le(cv.participants).all()
    and cv.tested.le(cv.sessions).all()
)
assert cv.loc[cv.Outcome == "LF/HF", "tested"].item() == 15
print("Verified all scenario effects and participant validation coverage.")
