"""Refit the two exposure outcomes used to annotate the exposure figure."""
from paper import a, load, key, pd, out

d, _, _ = load()
visits=d[['part-id','scenario','order','visit']].drop_duplicates()
session=d.set_index(key).drop(columns=['order','visit'])
a.mixed.FAMILIES=a.paired.FAMILIES={'PMV and SET':{'pmv':'PMV','SET_C':'SET (°C)'}}
model,_=a.mixed.analyze(session,visits)
pairs=a.module(7).session_effects(session)
table=model.merge(pairs,on=['Family','Outcome','Comparison','Contrast'],validate='one_to_one')
table.to_csv(out/'exposure_contrasts.csv',index=False)
