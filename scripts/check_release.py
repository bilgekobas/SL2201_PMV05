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
p=read("metadata/participants")
assert set(p.part_id)==set(s.part_id) and len(p)==11
assert p[["age_y","sex","height_cm","weight_kg","bmi","bsa_m2"]].notna().all().all()
assert p.sex.value_counts().to_dict()=={"M":6,"F":5}
assert s.session_date.notna().all() and s.groupby(["part_id","visit"]).session_date.nunique().eq(1).all()
assert s.groupby("part_id").session_date.nunique().eq(4).all()
assert s.session_date.min()=="2022-06-28" and s.session_date.max()=="2022-09-15"
m=read("data/minutes")
active=m[m.valid_session==1]
assert len(m)==15840 and len(active)==14579
assert active.hr_bpm.count()==14576
bounds=m[m.source_rows.gt(0)].groupby("session_id").minute.agg(["min","max"]).reindex(s.session_id)
for field,col in [("first_clock","min"),("last_clock","max")]:
    clock=pd.to_datetime(s.actual_start,format="%H:%M")+pd.to_timedelta(bounds[col].to_numpy(),unit="min")
    assert clock.dt.strftime("%H:%M").eq(s[field]).all()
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

from session_metrics import run as check_metrics
check_metrics(check=True)

selected=read("data/analysis_minutes")
assert selected[['session_id','minute']].equals(active[['session_id','minute']].reset_index(drop=True))
assert m.segment.value_counts().to_dict()=={'exposure':14579,'post_break':168,'pre_break':84,'candidate_break':47}
assert m.valid_session.isna().sum()==962
assert read("qc/exclusions").rule.nunique()==84
assert active.tonic_us.count()==14283 and active.skin_c.count()==14510
assert active.pmv_iso.count()==7270
for field,source in [('estimate','Model estimate'),('p_adjusted','Model Holm p')]:
    import numpy as np
    np.testing.assert_allclose(read('analysis/contrasts')[field],read('results/session/all_contrasts')[source])
print("Checked the primary break exclusions and synchronized analysis tables.")

# Reconstruct the five-minute means by independent forward/backward shifts.
for key in ["skin_c", "tonic_us", "hr_bpm"]:
    original = selected[key + "_unsmoothed"]
    np.testing.assert_allclose(original, active[key], equal_nan=True)
    adjacent = selected.session_id.eq(selected.session_id.shift()) & selected.minute.diff().eq(1)
    linked = adjacent & original.notna() & original.shift().notna()
    left = original.shift().where(linked)
    right = original.shift(-1).where(linked.shift(-1))
    mean = pd.concat([left.shift().where(linked), left, original, right,
                      right.shift(-1).where(linked.shift(-1))], axis=1).mean(axis=1)
    np.testing.assert_allclose(mean, selected[key], equal_nan=True, atol=1e-7)
early = read("results/baseline/common_contrasts")
assert len(early) == 54 and early.groupby(["signal","cut","model","effect"]).size().eq(1).all()
assert early.sessions.eq(early.signal.map({"EDA":83,"Wrist":84,"HR":84})).all()
assert early.query("model == 'unadjusted'").groupby(["signal","effect"]).estimate.nunique().eq(1).all()
assert 'BASELINEDATA' not in (root / 'docs/index.html').read_text(encoding="utf8")
print("Checked smoothing, missing values and matched early-window comparisons.")
