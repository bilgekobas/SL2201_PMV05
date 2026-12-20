from half_hour import *
from scipy.stats import false_discovery_control
for width in [15,30]:
 t=pd.read_csv(dest/f'contrasts_{width}.csv')
 assert len(t)==3*10*4*180//width
 for (kind,period),r in t[t.start>0].groupby(['kind','period']):
  r=r.sort_values('p')
  p=np.minimum(1,np.maximum.accumulate(r.p.values*np.arange(len(r),0,-1)))
  assert np.allclose(p,r.holm)
  assert len(r)==(4 if kind=='Within-session change' else 6)*3*(180//width-1)
r=pd.read_csv(dest/'contrasts_30.csv')
r=r[(r.period=='Pooled')&(r.start==150)&(r.kind=='Within-session change')]
assert len(r)==12 and r.n.eq(11).all()
r.to_csv(dest/'first_last.csv',index=False)
assert not ((pd.read_csv(dest/'contrasts_30.csv').query("kind=='Difference in changes'").holm<=.05).any())
vote=q.assign(comfortable=q.tcv.eq(0),cooling=q.tpv.lt(0),both=q.tcv.eq(0)&q.tpv.lt(0))
tab=vote.groupby('scenario').agg(responses=('tcv','size'),comfortable=('comfortable','sum'),cooling=('cooling','sum'),both=('both','sum'))
print(tab)
tab.to_csv(dest/'comfort_preference.csv')
assert tab.loc['T4','both']==4 and tab.loc['T2','both']==0
print('Verified')
