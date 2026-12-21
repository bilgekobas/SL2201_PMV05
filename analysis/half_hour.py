"""Run from the prepared repository root."""
from pathlib import Path
import sys
import pandas as pd,numpy as np
from itertools import combinations,product

from paper import a,load,phys,pers,sc
dest=Path(__file__).parent.parent/'results'
dest.mkdir(exist_ok=True)
d,q,fr=load()
fr['hr-clean']=fr.device
keys=['skin-temp-wrist-smooth','eda_us','hr-clean']
fr['eda_us']=fr.eda_tonic
mod=a.module(26)
mod.frames=fr
assert 'eda_us' not in a.paired.LOG and 'eda_us' not in a.ar.EXP
gmod=a.module(7)
def estimate(width,minimum):
 mod.starts=range(0,180,width)
 mod.cells=list(product(sc,pers,mod.starts))
 rows=[];stats=[];summ=[]
 for k in keys:
  b,c,diag,data=mod.paired_response(k,width,minimum)
  stats.append(dict(signal=k,bins=len(data),**diag))
  tab=data.set_index(a.key+['start'])[k].unstack('start')
  def shift(s,p):return mod.design(s,p,start)-mod.design(s,p,0)
  for row in mod.contrasts(k,b,c):
   _,kind,contrast,start,per,val,l,h,scale=row
   assert scale=='Difference'
   ss=contrast.split(' − ')
   def contrast_design(p):return shift(ss[0],p)-(shift(ss[1],p) if len(ss)>1 else 0)
   m,pm=map(contrast_design,pers)
   w=dict(zip(pers+['Pooled','Afternoon minus morning'],[m,pm,(m+pm)/2,pm-m]))[per]
   p=a.ar.effect(b,c,w,k)[3] if start else np.nan
   raw=(tab[start]-tab[0]).unstack(['scenario','cluster'])
   paired=raw[ss[0]]-(raw[ss[1]] if len(ss)>1 else 0)
   obs=paired.mean(axis=1) if per=='Pooled' else paired.Afternoon-paired.Morning if per=='Afternoon minus morning' else paired[per]
   met=gmod.interval(obs,k) if start else {'n':obs.count()}
   rows.append(dict(signal=k,kind=kind,contrast=contrast,start=start,period=per,model=val,low=l,high=h,p=p,**met))
  sex=d.groupby('part-id').sex.first()
  for s,h,se,j in product(sc,pers,'FM',mod.starts):
   v=tab.xs((s,h),level=['scenario','cluster'])
   v=v[v.index.map(sex)==se]
   obs=(v[j] if k=='eda_us' else v[j]-v[0]).dropna()
   summ.append([k,s,h,se,j,len(obs),obs.mean(),obs.sem()])
 r=pd.DataFrame(rows)
 r['holm']=r.groupby(['kind','period']).p.transform(lambda p:a.paired.holm(p.dropna()))
 r.to_csv(dest/f'contrasts_{width}.csv',index=False)
 pd.DataFrame(stats).to_csv(dest/f'diagnostics_{width}.csv',index=False)
 if width==30:
  pd.DataFrame(summ,columns='signal scenario period sex minute n mean se'.split()).to_csv(dest/'subgroups.csv',index=False)
  pooled=r[(r.period=='Pooled')&r.start.gt(0)&(r.kind=='Within-session change')]
  check=[]
  for (k,s),v in pooled.groupby(['signal','contrast']):
   def first(mask):return v.loc[mask,'start'].min() if mask.any() else np.nan
   check.append([k,s,first(v.holm<=.05),first(v['Paired g'].abs()>=.5),first(v['Paired g'].abs()>=.8)])
  pd.DataFrame(check,columns=['signal','scenario','first Holm <= .05','first abs g >= .5','first abs g >= .8']).to_csv(dest/'exploratory_thresholds.csv',index=False)
  print(pooled[pooled.start==150][['signal','contrast','model','low','high','holm','n','Paired g']].round(3).to_string(index=False))
  print(r[(r.kind=='Difference in changes')&(r.holm<=.1)][['signal','contrast','period','start','holm']].round(3).to_string(index=False))
 return r
if __name__=='__main__':
 estimate(30,10)
 estimate(15,5)
