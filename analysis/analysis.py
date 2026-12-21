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

out = here / "work"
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
    if "--repository-votes" in sys.argv:
        from hashlib import sha256
        workbook = here.parent / "data/inputs/00_SL2201_SubjectiveResponses.xlsx"
        if sha256(workbook.read_bytes()).hexdigest() != "ae775116c2166b40dd5ff21bd3583b7f65b7275eb403bf8dad2957e8db7ecd8e":
            raise ValueError("Unexpected repository questionnaire")
        run.download_inputs(inputs, combined_only=True)
    else:
        run.download_inputs(inputs)
        workbook = inputs / "00_SL2201_SubjectiveResponses.xlsx"
    src = inputs / "00_SL2201_CombinedData.csv"
    dst = data / "SET_timeseries_with_SET.csv"
    run.prepare_timeseries(src, dst)
    shutil.copyfile(
        workbook,
        data / "00_SL2201_SubjectiveResponses.xlsx",
    )
    a = pd.read_csv(dst, low_memory=False)
    old = pd.read_csv(src, low_memory=False)
    q = pd.read_csv(here.parent / "data/inputs/processed.csv", index_col="row")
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


if __name__ == "__main__":
    prepare()
