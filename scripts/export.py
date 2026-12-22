"""Export the manuscript sample using relative times and public study codes."""
from pathlib import Path
import sys
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"analysis"), str(root)]
from paper import a, load_upstream as load, key
from build import build
from verify import SCHEMA

def write(name, rows):
    df = pd.DataFrame(rows)
    assert not set(df) - set(SCHEMA[name]), (name, set(df)-set(SCHEMA[name]))
    df.reindex(columns=SCHEMA[name]).to_csv(root/(name+".csv"), index=False,
                                          float_format="%.10g", lineterminator="\n")

def identify(df):
    return df["part-id"]+"_"+df.scenario+"_"+df.cluster.str[:2]

d, q, fr = load()
raw, _ = a.ar.load(True)
_, audit = a.m.revised.session_votes()
d["session_id"] = identify(d)
fr["session_id"] = identify(fr)
assert len(d)==d.session_id.nunique()==88 and d["part-id"].nunique()==11
assert len(fr)==14878 and not fr.duplicated(key+["time-elapsed"]).any()
assert (fr["time-elapsed"]%1==0).all()
extra = raw.groupby(key+["unix"],as_index=False).agg(
    source_rows=("unix","size"), v_ms=("v","median"), clo=("clo","median"), met=("met","median"))
fr = fr.merge(extra,on=key+["unix"],validate="one_to_one")
assert len(fr)==14878
fr = fr.sort_values(["session_id","time-elapsed"]).reset_index(drop=True)
ids = pd.DataFrame(dict(part_id=fr["part-id"], session_id=fr.session_id,
                        minute=fr["time-elapsed"].astype(int)))
# Use only the current prepared manuscript sample. The Zenodo deposit is upstream.
assert len(raw.drop_duplicates(key+["unix"])) == len(fr)
fields = {"age":"age_y","sex":"sex","height":"height_cm","weight":"weight_kg",
          "bmi":"bmi","bsa":"bsa_m2"}
people = raw.groupby("part-id")[list(fields)]
assert people.nunique().eq(1).all().all()
people = people.first().rename(columns=fields).rename_axis("part_id").reset_index()
assert len(people)==11 and people.notna().all().all()
write("metadata/participants", people.assign(exp_id="SL2201",cohort="PMV05"))

# Follow the manuscript vote alignment using local clock labels and elapsed minutes.
x = raw.copy()
x["clock"] = pd.to_datetime(x.date+" "+x.time,format="%d-%m-%y %H:%M:%S")
x["origin"] = x.clock - pd.to_timedelta(x["time-elapsed"],unit="min")
groups = x.groupby(identify(x))
assert groups.origin.nunique().eq(1).all() and set(groups.groups)==set(d.session_id)
timing = groups.agg(origin=("origin","first"),first=("clock","min"),last=("clock","max"))
def times(sid):
    t = timing.loc[sid]
    return dict(session_date=t.origin.date().isoformat(),actual_start=t.origin.strftime("%H:%M"),
                first_clock=t["first"].strftime("%H:%M"),last_clock=t["last"].strftime("%H:%M"),
                notes="Start derived from local time minus elapsed minutes. End unverified.")
conditions=fr.groupby("session_id")[["clo","met"]]
assert conditions.nunique().max().max()==1
levels=conditions.first()
sequence=d.sort_values("order").groupby("part-id").scenario.agg(lambda s:"-".join(s.unique()))
write("metadata/sessions", [dict(exp_id="SL2201",part_id=r["part-id"],session_id=r.session_id,
    **times(r.session_id),condition_id=r.scenario,minutes=180,period=r.cluster,visit=int(r.order),
    clothing_description=("T-shirt and shorts or knee-length skirt" if r.scenario=="T4" else "Long-sleeved shirt and long trousers")
        + " (prescribed, total includes chair)",
    room="SenseLab",sequence_code=sequence[r["part-id"]],clo=levels.loc[r.session_id,"clo"],
    met=levels.loc[r.session_id,"met"],phase="exposure",source="pmv_current",status="included") for _,r in d.iterrows()])
write("metadata/signal_links",[dict(session_id=sid,table="data/physiology",field=k,
    metric_id=k,start_s=0,end_s=10800) for sid in d.session_id for k in ("hr_bpm","skin_c","tonic_us")])
write("data/context",ids.assign(source_rows=fr.source_rows,on_break=0,conflict=0,
    segment="exposure",location="Lab",valid_session=1))
# Supplementary harmonised estimates only. Retain the published MRT input
# without claiming that the original globe correction used ISO 7726.
from pythermalcomfort.models import pmv_ppd_iso
from pythermalcomfort.utilities import operative_tmp, v_relative
ta,tr,v,rh,met,clo=(fr[k].to_numpy() for k in ("tdb","mrt","v_ms","rh","met","clo"))
vr=v_relative(v,met)
kwargs=dict(tdb=ta,tr=tr,vr=vr,rh=rh,met=met,clo=clo,round_output=False)
limited=pmv_ppd_iso(**kwargs)
full=pmv_ppd_iso(**kwargs,limit_inputs=False)
write("data/climate",ids.assign(ta_c=ta,tg_c=fr.tg,v_ms=v,rh_pct=rh,
    co2_ppm=fr.co2,clo=clo,met=met,outdoor_c=fr["tout-measured"],
    archived_top_c=fr.top,archived_pmv=fr.pmv,in_room=1,
    top_iso_c=operative_tmp(ta,tr,v,standard="ISO"),vr_ms=vr,
    pmv_iso=limited.pmv,ppd_iso_pct=limited.ppd,
    pmv_unrestricted=full.pmv,ppd_unrestricted_pct=full.ppd,
    outside_iso_limits=pd.isna(limited.pmv)&pd.notna(full.pmv)))
write("data/physiology",ids.assign(hr_bpm=fr.device,skin_c=fr["skin-temp-wrist-smooth"],
    tonic_us=fr.eda_tonic))
# Fields without a standard column retain their source names in a companion file.
pd.concat([ids,fr[["mrt","ppd","SET_C","rmssd","hr-clean"]]],axis=1).to_csv(
    root/"data/exposure_extra.csv",index=False,float_format="%.10g")
audit["session_id"]=identify(audit)
audit["offset"]=(audit.clock-audit.origin).dt.total_seconds()
votes=d.dropna(subset=["tsv","tcv","tpv"]).merge(
    audit[["session_id","offset","eligible","questionnaire_scenario"]],on="session_id",validate="one_to_one")
assert len(votes)==83 and votes.eligible.sum()==48
timed=[]
deviations=[]
for _,r in votes.iterrows():
    if r.eligible:
        for field in ("tsv","tcv","tpv"):
            timed.append(dict(session_id=r.session_id,minute=int(r.offset//60),second=r.offset,
                scale_id=field,feedback=field,value=r[field]))
    else:
        deviations.append(dict(session_id=r.session_id,phase="endpoint",expected="within exposure",
            observed="outside exposure",impact="no minute match",decision="retain session vote"))
    if r.scenario!=r.questionnaire_scenario:
        deviations.append(dict(session_id=r.session_id,phase="endpoint",expected=r.scenario,
            observed=r.questionnaire_scenario,impact="scenario mismatch",decision="use logged visit"))
write("data/thermal_votes",timed)
write("qc/deviations",deviations)
votes[["session_id","tsv","tcv","tpv","eligible"]].rename(columns={"eligible":"within_exposure"}).to_csv(
    root/"data/endpoint_votes.csv",index=False,float_format="%.10g")
contrasts=pd.read_csv(root/"results/session/all_contrasts.csv")
write("analysis/contrasts",[dict(outcome=r.Outcome,contrast=r.Comparison+" / "+r.Contrast,
    estimate=r["Model estimate"],unit=r["Model scale"],ci_low=r["95% CI low"],ci_high=r["95% CI high"],
    p_value=r["Model p"],p_adjusted=r["Model Holm p"],model=r.Family+" session model")
    for _,r in contrasts.iterrows()])
from apply_breaks import apply_breaks
apply_breaks()
build()
from session_metrics import run as summarize_sessions
summarize_sessions()
