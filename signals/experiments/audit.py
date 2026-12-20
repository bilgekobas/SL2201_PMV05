from process import *

a = pd.read_csv(
    root / "Git/01 Data/00_SL2201_CombinedData.csv", low_memory=False
).rename(
    columns={
        "part-id": "part_id",
        "hr-clean": "hr_clean",
        "lf/hf": "lf_hf",
        "skin-temp-wrist-smooth": "skin_temp",
    }
)
b = pd.read_csv(root / "Data/00_Filtered_combined.csv", low_memory=False)
cols = ["hr_clean", "rmssd", "lf_hf"]
g = a[(a["lab-id"] == "SL") & (a["break"] != 1)]
print(len(a), len(g))
g = g[g["time-elapsed"].between(2, 179, inclusive="left")]
print(len(g))
for c in ["skin_temp", "EDA_Tonic"] + cols:
    z = g.groupby(["part_id", "scenario"])[c].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )
    g = g[z.abs().le(3) | g[c].isna()]
    print(c, len(g))
g = g.dropna(subset=["part_id", "skin_temp", "EDA_Tonic"] + cols)
key = ["session-id", "unix"]
for order in ["after", "before"]:
    if order == "before":
        g = a[
            (a["lab-id"] == "SL")
            & (a["break"] != 1)
            & a["time-elapsed"].between(2, 179, inclusive="left")
        ].dropna(subset=["part_id", "skin_temp", "EDA_Tonic"] + cols)
        for c in ["skin_temp", "EDA_Tonic"] + cols:
            z = g.groupby(["part_id", "scenario"])[c].transform(
                lambda x: (x - x.mean()) / x.std(ddof=0)
            )
            g = g[z.abs().le(3) | g[c].isna()]
    print(
        order,
        len(g),
        g[key + cols]
        .value_counts()
        .subtract(b[key + cols].value_counts(), fill_value=0)
        .abs()
        .sum(),
    )
h = pd.read_csv(
    d / "PMV05_Dataset_Full_HeartPy240s.csv",
    usecols=["UNIX_start", "bpm", "rmssd", "lf/hf"],
).set_index("UNIX_start")
v = h.groupby(h.index // 60).mean().reindex(b.unix // 60)
q = b[key + cols].copy()
for c, old in zip(cols, ["bpm", "rmssd", "lf/hf"]):
    q["reconstructed_" + c] = v[old].values
    print(c, np.isclose(b[c], v[old].values, rtol=1e-7).sum())
q.to_csv(out / "legacy_reconstruction.csv", index=False)
