"""Reproduce the revised manuscript analysis from the public Zenodo release."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RECORD = "https://zenodo.org/records/16906420/files/"
INPUTS = {
    "00_SL2201_CombinedData.csv": "4ce989c1207f8094e14faf1a117f063fb6b7d6b3f9e672e34a2777d9a96a639a",
    "00_SL2201_SubjectiveResponses.xlsx": "ae775116c2166b40dd5ff21bd3583b7f65b7275eb403bf8dad2957e8db7ecd8e",
}


def download_inputs(directory, combined_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in INPUTS.items():
        if combined_only and name.endswith(".xlsx"):
            continue
        path = directory / name
        if not path.exists():
            with urlopen(RECORD + name + "?download=1", timeout=120) as response:
                body = response.read()
            if sha256(body).hexdigest() != digest:
                raise ValueError(f"Published file failed checksum: {name}")
            path.write_bytes(body)
        elif sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input does not match the published file: {path}")


def prepare_timeseries(source, destination):
    import pandas as pd
    from pythermalcomfort.models import set_tmp

    data = pd.read_csv(source)
    data.columns = data.columns.str.lower()
    data = data.loc[data["break"].ne(1)].copy()
    data["tr_C"] = data["mrt"]
    data["rh"] = data["rh"].clip(1, 100)
    columns = ["tdb", "tr_C", "v", "rh", "met", "clo"]
    unique = data[columns].drop_duplicates().copy()
    unique["SET_C"] = set_tmp(
        tdb=unique.tdb.to_numpy(),
        tr=unique.tr_C.to_numpy(),
        v=unique.v.to_numpy(),
        rh=unique.rh.to_numpy(),
        met=unique.met.to_numpy(),
        clo=unique.clo.to_numpy(),
        wme=0,
    ).set
    data = data.merge(unique, on=columns, how="left", validate="many_to_one", sort=False)
    assert len(data) == 15797
    data.to_csv(destination, index=False)
