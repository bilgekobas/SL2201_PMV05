"""Descriptive session medians on eligible minutes, with per-signal counts."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import math

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {"archived_pmv":"1","archived_top_c":"degC","SET_C":"degC",
          "hr_bpm":"bpm","skin_c":"degC","tonic_us":"uS","phasic_mean_us":"uS",
          "phasic_rms_us":"uS","top_iso_c":"degC","pmv_iso":"1","ppd_iso_pct":"%"}
HEADER = "session_id signal segment value unit n_valid metric_id".split()

def read(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)

def summaries(root):
    data=root/"data"
    extra=data/"exposure_extra.csv"
    temps={(r["session_id"],r["minute"]):r["SET_C"] for r in read(extra)} if extra.exists() else {}
    obs=defaultdict(list)
    import sys
    sys.path.insert(0,str(ROOT/'analysis'))
    from smoothing import smooth
    import pandas as pd
    eligible=pd.read_csv(data/"minutes.csv",dtype=str,keep_default_na=False).query("valid_session == '1'").copy()
    for r in smooth(eligible).fillna("").to_dict("records"):
        if r["valid_session"].lower() not in ("true","1"):
            continue
        sid=r["session_id"]
        r["SET_C"]=temps.get((sid,r["minute"]),"")
        for field in FIELDS:
            if r.get(field,""):
                value=float(r[field])
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite {field} in {sid}")
                obs[sid,field].append(value)
    for sid,field in sorted(obs):
        values=obs[sid,field]
        yield [sid,"set_c" if field=="SET_C" else field,"exposure",format(median(values),".10g"),FIELDS[field],str(len(values)),""]

def run(root=ROOT,check=False):
    path=root/"data/session_metrics.csv"
    rows=list(summaries(root))
    if check:
        with path.open(newline="") as stream:
            if list(csv.reader(stream)) != [HEADER]+rows:
                raise ValueError("Rebuild data/session_metrics.csv")
    else:
        with path.open("w",newline="") as stream:
            writer=csv.writer(stream,lineterminator="\n")
            writer.writerow(HEADER)
            writer.writerows(rows)
    print(len(rows),"eligible session summaries")

if __name__=="__main__":
    import sys
    run(check="--check" in sys.argv)
