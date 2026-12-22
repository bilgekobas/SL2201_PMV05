"""Current paper. Run after analysis.py prepare. Historical outputs remain separate."""

import sys
from itertools import product

import analysis as a
import numpy as np
import pandas as pd

a.out = a.here.parent / "results/session"
out = a.out


def save(d, k):
    a.save(d, k)


key = a.key
sc = a.paired.CONDITIONS
pers = ["Morning", "Afternoon"]
phys = dict(a.paired.FAMILIES["Physiology"])
del phys["lf/hf"]
votes = {**a.paired.FAMILIES["Questionnaire"], "tpv": "Thermal preference vote"}
a.paired.ORDINAL.add("tpv")
a.mixed.FAMILIES = a.paired.FAMILIES = {"Physiology": phys, "Questionnaire": votes}


def load_upstream():
    d, audit = a.m.load()
    q = (
        pd.read_excel(a.data / "00_SL2201_SubjectiveResponses.xlsx", header=1)
        .dropna(subset=["part-id", "scenario", "cluster", "datetime"])
        .copy()
    )
    q["part-id"] = "SL2201_" + q["part-id"].str.strip()
    q["cluster"] = q.cluster.str.split("_").str[-1]
    q["clock"] = pd.to_datetime(q.datetime)
    q = q.drop(columns="scenario").merge(
        audit[["part-id", "cluster", "clock", "scenario", "tsv", "tcv"]],
        on=["part-id", "cluster", "clock", "tsv", "tcv"],
        validate="one_to_one",
    )
    assert len(q) == 83 and (q.tpv == q["thermal-preference"] - 4).all()
    raw = pd.read_csv(a.data / "SET_timeseries_with_SET.csv", low_memory=False)
    hr = pd.read_csv(a.here.parent / "data/inputs/device_minutes.csv", index_col="row")
    assert hr.index.equals(raw.index)
    raw["device"] = hr.device_bpm
    sex = raw.groupby("part-id").sex.first()
    raw = raw[
        (raw["lab-id"] == "SL")
        & (raw.location == "Lab")
        & raw["break"].ne(1)
        & raw["time-elapsed"].between(0, 179)
    ]
    _, fr = a.ar.load(True)
    fr = fr.merge(
        raw.groupby(key + ["unix"]).device.median().reset_index(),
        on=key + ["unix"],
        validate="one_to_one",
    )
    assert len(fr) == 14878
    d = d.merge(q[key + ["tpv"]], how="left", on=key, validate="one_to_one").join(
        sex, on="part-id"
    )
    d = d.join(fr.groupby(key).device.median(), on=key)
    d["pulse"] = d["hr-clean"]
    d["hr-clean"] = d.device
    return d, q, fr


def load(smoothed=True, split=None):
    root=a.here.parent
    read=lambda p:pd.read_csv(root/p)
    x=read('data/minutes.csv').query('valid_session==1')
    assert len(x)==14579 and x.session_id.nunique()==88
    x=x.merge(read('data/exposure_extra.csv'),on=['part_id','session_id','minute'],validate='one_to_one')
    x=x.merge(read('metadata/sessions.csv')[['session_id','visit','period','condition_id','actual_start','session_date']],on='session_id')
    x=x.merge(read('metadata/participants.csv')[['part_id','sex']],on='part_id')
    if smoothed:
        from smoothing import smooth
        x=smooth(x.sort_values(['session_id','minute']),split)
    x=x.rename(columns={'ta_c':'tdb','part_id':'part-id','condition_id':'scenario','period':'cluster','minute':'time-elapsed','skin_c':'skin-temp-wrist-smooth','tonic_us':'eda_tonic','hr_bpm':'device','visit':'order','archived_pmv':'pmv','archived_top_c':'top'})
    x['visit']=x.groupby(['part-id','scenario']).ngroup()
    x['session']=x.groupby(key).ngroup()
    x['unix']=(pd.to_datetime(x.session_date+' '+x.actual_start).dt.tz_localize('Europe/Berlin').astype('datetime64[ns, Europe/Berlin]').astype('int64')//10**9 + 60*x['time-elapsed'])
    x=x.sort_values(key+['unix']).reset_index(drop=True)
    q=read('data/endpoint_votes.csv').merge(x[key+['session_id']].drop_duplicates(),on='session_id')
    d=x.groupby(key,as_index=False).median(numeric_only=True).merge(x[key+['sex']].drop_duplicates(),on=key).merge(q[key+list(votes)],how='left',on=key)
    d['pulse']=d['hr-clean']
    d['hr-clean']=d.device
    assert len(d)==88 and d.tsv.count()==83
    return d,q,x.drop(columns="sex")

def sessions():
    d, q, fr = load()
    h = fr.groupby(key)[
        ["device", "hr-clean", "rmssd", "skin-temp-wrist-smooth", "eda_tonic"]
    ].count()
    print(
        h.describe(),
        d[["device", "pulse"]].describe(),
        (d.device - d.pulse).describe(),
        flush=True,
    )
    save(h.reset_index(), "coverage")
    save(d[key + ["device", "pulse"]], "hr_sessions")
    vi = d[["part-id", "scenario", "order", "visit"]].drop_duplicates()
    session = d.set_index(key).drop(columns=["order", "visit"])
    res, diag = a.mixed.analyze(session, vi)

    # Reserve the original five physiological test slots per comparison.
    def adjust(p):
        extra = len(p) // 4
        return a.paired.holm(
            pd.concat([p, pd.Series(np.ones(extra), index=range(-extra, 0))])
        ).loc[p.index]

    ix = res.Family.eq("Physiology")
    res.loc[ix, "Model Holm p"] = (
        res[ix].groupby("Comparison")["Model p"].transform(adjust)
    )
    save(res, "session_contrasts")
    save(diag, "session_diagnostics")
    save(a.module(7).session_effects(session), "session_effects")
    print("Session models fitted", flush=True)
    import reporting


    reporting.publish(a, d)


def trajectories():
    d, q, fr = load()
    fr["hr-clean"] = fr.device
    mod = a.module(26)
    mod.starts = range(0, 180, 15)
    mod.cells = list(product(sc, pers, mod.starts))
    mod.frames = fr
    a.ar.FAMILIES = {"Physiology": {k: phys[k] for k in list(phys)[:3]}}
    tab = []
    diags = []
    for k in a.ar.FAMILIES["Physiology"]:
        print(k, flush=True)
        b, c, diag, dat = mod.paired_response(k, 15, 5)
        diags.append(dict(signal=k, rows=len(dat), **diag))
        for row in mod.contrasts(k, b, c):
            _, kind, contrast, start, period, *_ = row

            def change(s, p):
                return mod.design(s, p, start) - mod.design(s, p, 0)

            def w(p):
                ss = contrast.split(" − ")
                return change(ss[0], p) - (change(ss[1], p) if len(ss) > 1 else 0)

            m, h = map(w, pers)
            weight = dict(
                zip(
                    pers + ["Pooled", "Afternoon minus morning"],
                    [m, h, (m + h) / 2, h - m],
                )
            )[period]
            pv = a.ar.effect(b, c, weight, k)[3] if start else np.nan
            tab.append(row + [pv])
    t = pd.DataFrame(
        tab,
        columns=[
            "Signal",
            "Comparison",
            "Contrast",
            "Bin start",
            "Period",
            "Estimate",
            "CI low",
            "CI high",
            "Scale",
            "p",
        ],
    )
    t["Holm"] = t.groupby(["Comparison", "Period"]).p.transform(
        lambda p: a.paired.holm(p.dropna())
    )
    save(t, "categorical")
    save(pd.DataFrame(diags), "categorical_diagnostics")
    save(a.module(7).bin_effects(fr, 15, 15, 5), "paired_bins_15")


if __name__ == "__main__":
    if "models" in sys.argv or len(sys.argv) == 1:
        sessions()
    if "bins" in sys.argv or len(sys.argv) == 1:
        trajectories()
