from pathlib import Path
import sys
import pandas as pd,numpy as np

from paper import a,load,phys,votes,key
dst=Path(__file__).parent.parent/'results';dst.mkdir(exist_ok=True)
d,q,fr=load()
assert np.allclose(d.pmv,fr.groupby(key).pmv.median().reindex(pd.MultiIndex.from_frame(d[key])))
if __name__=='__main__':
 results=[];sizes=[];pair_rows=[];coverage=[];checks=[]
 for name,keep in [('all',d.pmv.notna()),('0.35-0.65',d.pmv.between(.35,.65)),('0.40-0.60',d.pmv.between(.40,.60)),('0.45-0.55',d.pmv.between(.45,.55))]:
  sub=d[keep].copy()
  for sc,x in sub.groupby('scenario'):
   coverage.append([name,sc,len(x),x.pmv.median(),x.tpv.count(),x.tpv.lt(0).sum()])
  import itertools
  pairs=[]
  for k,label in {**phys,**votes}.items():
   x=sub.dropna(subset=[k])
   sets=[set(x.loc[x.scenario==i,'part-id']) for i in ['T1','T2','T3','T4']]
   pairs.append([label,len(x),len(set.union(*sets)),len(set.intersection(*sets)),*map(len,sets),*[len(i&j) for i,j in itertools.combinations(sets,2)]])
  z=pd.DataFrame(pairs,columns='outcome sessions participants all4 T1 T2 T3 T4 T12 T13 T14 T23 T24 T34'.split())
  print(z.to_string(index=False),flush=True)
  pair_rows.append(z.assign(band=name))
  print(name,len(sub),sub.tpv.count(),flush=True)
  vi=sub[['part-id','scenario','order','visit']].drop_duplicates()
  s=sub.set_index(key).drop(columns=['order','visit'])
  sizes.append([name,len(s),len(vi),sub.tpv.count(),*sub.groupby('scenario').size()])
  for family,labels in [('Physiology',phys),('Questionnaire',votes)]:
   a.mixed.FAMILIES={family:labels}
   r,diag=a.mixed.analyze(s,vi)
   print(diag,flush=True)
   checks.append(diag.assign(band=name))
   r=r[r.Comparison=='Scenario'].copy()
   if family=='Physiology':
    r['Model Holm p']=a.paired.holm(pd.concat([r['Model p'],pd.Series(np.ones(6),index=range(-6,0))])).loc[r.index]
   r['filter']=name
   results.append(r)

   print(r[r.Contrast=='T4 − T2'][['Outcome','Model estimate','95% CI low','95% CI high','Model Holm p']].round(4).to_string(index=False),flush=True)

 for fn,table in [('pairs',pd.concat(pair_rows)),('coverage',pd.DataFrame(coverage,columns='band scenario sessions median_pmv votes cooler'.split())),('diagnostics',pd.concat(checks)),('sizes',pd.DataFrame(sizes,columns='band sessions visits votes T1 T2 T3 T4'.split())),('contrasts',pd.concat(results))]:
  table.to_csv(dst/('pmv_'+fn+'.csv'),index=False)
