"""Cross-check exported rows against the manuscript tables without downloads."""
from pathlib import Path
import pandas as pd
import sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from verify import validate

validate(release=True)
def read(name):
    return pd.read_csv(root/(name+".csv"))

s=read("metadata/sessions")
assert len(s)==88 and s.part_id.nunique()==11
assert (s.groupby(["part_id","visit"]).period.nunique()==2).all()
assert len(s.groupby(["part_id","visit"]))==44
m=read("data/minutes")
active=m[m.valid_session==1]
assert len(m)==15840 and len(active)==14878
assert active.hr_bpm.count()==14875
coverage=read("results/session/coverage").rename(columns={"part-id":"part_id","scenario":"condition_id","cluster":"period"})
lookup=s.merge(coverage,on=["part_id","condition_id","period"],validate="one_to_one").set_index("session_id")
assert len(lookup)==88
for field,source in [("hr_bpm","device"),("tonic_us","eda_tonic"),("skin_c","skin-temp-wrist-smooth")]:
    assert active.groupby("session_id")[field].count().equals(lookup[source].sort_index())
v=read("data/endpoint_votes")
assert len(v)==v.session_id.nunique()==83 and set(v.session_id)<=set(s.session_id)
timed=read("data/thermal_votes").pivot(index="session_id",columns="scale_id",values="value")
assert len(timed)==48
assert timed.equals(v[v.within_exposure].set_index("session_id")[timed.columns].sort_index())
assert (root/"docs/index.html").read_bytes()==(root/"results/overview.html").read_bytes()
assert len(read("results/contrasts_30"))==720 and len(read("results/contrasts_15"))==1440
assert len(read("analysis/contrasts"))==len(read("results/session/all_contrasts"))==106
print("Verified visits, sessions, signal counts, questionnaire alignment and current outputs.")
