"""Rebuild primary eligibility from the observed starts and frozen event ledger."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def apply_breaks():
    data = ROOT / 'data'
    x = pd.read_csv(data/'context.csv', dtype=str, keep_default_na=False)
    assert len(x)==14878 and not x.duplicated(['session_id','minute']).any()
    assert x.on_break.eq('0').all() and x.conflict.eq('0').all()
    x['valid_session']='1'
    x['segment']='exposure'
    events=pd.read_csv(ROOT/'analysis/primary/breaks.csv')
    assert events.event_id.nunique()==len(events)==84
    reasons=[]
    times=x.minute.astype(int)
    for r in events.itertuples():
        sid=x.session_id.eq(r.session_id)
        spans=[(r.first_min-1,r.first_min-1,'pre_break'),(r.last_min+1,r.last_min+2,'post_break')]
        if r.source=='recorded':
            assert not (sid & times.between(r.first_min,r.last_min)).any()
        else:
            spans.append((r.first_min,r.last_min,'candidate_break'))
        for start,end,reason in spans:
            k=sid & times.between(start,end)
            assert k.sum()==end-start+1 and x.loc[k,'valid_session'].eq('1').all()
            x.loc[k,['valid_session','segment']]=['0',reason]
            reasons.append([r.session_id,'all',start*60,(end+1)*60,reason,'exclude',r.event_id,''])
    assert x.valid_session.eq('1').sum()==14579
    x.to_csv(data/'context.csv',index=False)
    pd.DataFrame(reasons,columns='session_id signal start_s end_s reason decision rule application_id'.split()).to_csv(ROOT/'qc/exclusions.csv',index=False)

if __name__=='__main__':
    apply_breaks()
