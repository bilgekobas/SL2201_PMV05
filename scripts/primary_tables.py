"""Publish the selected analysis rows and linked paper tables."""
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
src=root/'results'
tables=src/'tables'
keys=['part_id','session_id','minute']
grid=pd.read_csv(root/'data/minutes.csv',dtype=str,keep_default_na=False)
extra=pd.read_csv(root/'data/exposure_extra.csv',dtype=str,keep_default_na=False)
selected=grid.loc[grid.valid_session.eq('1')].merge(extra,on=keys,validate='one_to_one')
assert len(selected)==14579
import sys
sys.path.insert(0,str(root/'analysis'))
from smoothing import smooth, SIGNALS
smoothed = smooth(selected)
for col in SIGNALS:
    selected[col+'_unsmoothed']=selected[col]
    selected[col]=smoothed[col]
selected.to_csv(root/'data/analysis_minutes.csv',index=False)
res=pd.read_csv(src/'session/all_contrasts.csv')
diagnostics=pd.read_csv(src/'session/session_diagnostics.csv').set_index('Outcome')
pd.DataFrame(dict(outcome=res.Outcome,contrast=res.Comparison+' / '+res.Contrast,
    estimate=res['Model estimate'],unit=res['Model scale'],ci_low=res['95% CI low'],
    ci_high=res['95% CI high'],p_value=res['Model p'],p_adjusted=res['Model Holm p'],
    model=res.Family+' session model',n_participants=res.Outcome.map(diagnostics.Participants))).to_csv(root/'analysis/contrasts.csv',index=False,float_format='%.10g')
session=pd.read_csv(root/'metadata/sessions.csv')[['session_id','condition_id','period']]
x=selected.merge(session,on='session_id')
cols=['archived_pmv','archived_top_c','SET_C','skin_c','tonic_us','hr_bpm','rmssd']
x[cols]=x[cols].apply(pd.to_numeric,errors='raise')
a=x.groupby(['condition_id','period','session_id'])[cols].median()
levels=a.groupby(level=[0,1]).agg(['count','median',lambda v:v.quantile(.25),lambda v:v.quantile(.75)]).rename(columns={'<lambda_0>':'q25','<lambda_1>':'q75'})
levels.columns=['_'.join(pair) for pair in levels.columns]
levels.to_csv(tables/'levels.csv',float_format='%.8g')
counts=x.groupby(['condition_id','period'])[cols].count()
counts.to_csv(tables/'eligible_counts.csv')
assert counts.hr_bpm.sum()==14576 and counts.skin_c.sum()==14510 and counts.tonic_us.sum()==14283
pd.read_csv(src/'period_check.csv').merge(pd.read_csv(src/'table5.csv').query("term=='Period'")[['outcome','LR','delta','f','holm']],on='outcome',suffixes=('_sign_flip','_model'),validate='one_to_one').to_csv(tables/'period_effects.csv',index=False)
