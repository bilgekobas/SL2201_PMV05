from process import *

b = pd.read_csv(out / "all_windows.csv")
metrics = [
    "hr_clean",
    "ibi",
    "sdnn",
    "sdsd",
    "rmssd",
    "pnn20",
    "pnn50",
    "lf",
    "hf",
    "lf_hf",
    "lf_nu",
    "hf_nu",
]
for name in ["00_Filtered_combined", "00_SL2201_CombinedData"]:
    a = pd.read_csv(root / "Data" / (name + ".csv"), low_memory=False)
    a["Participant"] = a.iloc[:, 7].str.split("_").str[-1]
    cols = [
        "unix",
        "Participant",
        "device_id",
        "archive",
        "qc",
        "coverage",
        "accepted",
        "pairs",
        "max_gap_s",
        "device_hr",
    ] + metrics
    v = b.loc[b.Lab == "SenseLab_Munich", cols]
    m = a.drop(columns=a.columns[19:42]).merge(
        v, on=["Participant", "unix"], how="left", validate="many_to_one"
    )
    assert len(m) == len(a) and m.qc.notna().all()
    m.to_csv(out / (name + "_reprocessed.csv"), index=False)
    g = m.groupby("session-id")[["hr_clean", "rmssd", "lf_hf"]].count()
    g.insert(0, "rows", m.groupby("session-id").size())
    g.to_csv(out / (name + "_coverage.csv"))
    print(name, m.qc.value_counts(), g.min())
    for c in ["hr_clean", "rmssd", "lf_hf"]:
        old = a[c if c in a else c.replace("_", "-" if c == "hr_clean" else "/")]
        k = m[c].notna() & old.notna()
        print(c, k.sum(), old[k].median(), m.loc[k, c].median())
    print((m.hr_clean - m.device_hr).abs().describe())
