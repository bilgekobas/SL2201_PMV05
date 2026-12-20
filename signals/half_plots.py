"""Run from the prepared repository root."""
import sys
from pathlib import Path
import numpy as np,pandas as pd

from paper import a,load,phys,sc,pers,votes,out
g=a.module(16).g
d,q,fr=load()
dest=Path(__file__).parent/'revision';g.OUT=dest/'Figures';g.OUT.mkdir(parents=True,exist_ok=True)
def read(s):return pd.read_csv(out/(s+'.csv'))
model=read('all_contrasts')
keys=list(phys)[:3]
names=['Wrist skin temperature (°C)','Tonic EDA (µS)','Heart rate (bpm)']
K='#151515';P='#E91858';G='#515151';L='#B5B5B5';C=[K,'#229C9C','#E49912',P]
def new(w,h):
 global f
 f=g.Figure(w,h)
def txt(x,y,s,size=16,c=K,b=400,anchor='middle'):f.text(x,y,str(s).replace('-','−'),size,c,b,anchor)
def ln(x,y,X,Y,c=K,w=1.6,dash='none'):f.line(x,y,X,Y,c,w,dash)
def rect(x,y,w,h,c):f.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
def point(x,y,c=K,r=4,open=False):f.dot(x,y,c,open,r)
def err(x,y,v,l,h,c=K,r=4,cap=5,open=False):
 ln(x,y(l),x,y(h),c,2)
 for t in (l,h):ln(x-cap,y(t),x+cap,y(t),c,1.8)
 point(x,y(v),c,r,open)
def axis(x,t,w,h,ticks,ref=None,vertical=False):
 def y(v):return t+h-h*(v-ticks[0])/(ticks[-1]-ticks[0])
 for v in ticks:
  ln(x,y(v),x+w,y(v),G if ref==v else L,1.3 if v==ref else .9,'none' if vertical or ref==v else '5 4')
  ln(x-6,y(v),x,y(v),K,1.6)
  txt(x-11,y(v)+5,f'{v:g}',15,K,400,'end')
 ln(x,t,x,t+h,K,2);ln(x,t+h,x+w,t+h,K,2)
 return y
def ticks(v):
 lo,hi=np.nanmin(v),np.nanmax(v)
 step=next(k for i in range(-4,5) for k in 10.**i*np.array([1,1.5,2,2.5,5]) if (hi-lo)/k<=6)
 return np.arange(np.floor(lo/step),np.ceil(hi/step)+1)*step
def axsc(x,t,w,h,ts,ref=None):
 y=axis(x,t,w,h,ts,ref)
 xs=x+(np.arange(4)+.5)*w/4
 for xx,s in zip(xs,sc):
  ln(xx,t+h,xx,t+h+6);txt(xx,t+h+26,s,17)
 return xs,y
def bracket(x1,x2,y,label,c=K,size=16):
 ln(x1,y,x2,y,c,1.6);txt((x1+x2)/2,y-6,label,size,c,700 if c==K else 400)
def pv(v):return '<.001' if v<.001 else f'{v:.3f}'.lstrip('0')
def selected(u):
 return u[(u['Paired g'].abs()>=.5)|(u['Model Holm p']<=.1)].copy()
def pooled(ex=False):
 if ex:
  u=pd.read_csv(a.here/'results/session_contrasts.csv').merge(pd.read_csv(a.here/'results/session_effects.csv'),on=['Family','Outcome','Comparison','Contrast'])
  labels=['PMV','SET (°C)'];kk=['pmv','SET_C']
 else:u=model;labels=[phys[k] for k in keys];kk=keys
 width=490 if ex else 365;w=width-76
 new(width*len(kk)+16,543 if ex else 500)
 for j,k in enumerate(kk):
  x=64+width*j
  txt(x+w/2,31,labels[j] if ex else names[j],20,K,700)
  z=selected(u[(u.Outcome==labels[j])&(u.Comparison=='Scenario')])
  z['span']=z.Contrast.map(lambda t:int(t[1])-int(t[-1]))
  top=247 if ex else 198;h=245
  vs=d[k].to_numpy() if ex else np.array(list(a.module(14).group_estimates(d,k,True).values()))
  ts=ticks(vs)
  xs,y=axsc(x,top,w,h,ts)
  if ex and not j:ln(x,y(.5),x+w,y(.5),K,1.8,'5 4')
  for m,xx in enumerate(xs):
   if ex:
    a1=d.loc[d.scenario==sc[m],k]
    for dx,v in zip(np.random.default_rng(42).permutation(np.linspace(-28,28,len(a1))),a1):point(xx+dx,y(v),K,3.8,True)
    ln(xx-31,y(a1.median()),xx+31,y(a1.median()),P,4)
   else:err(xx,y,*vs[m],K,5,7)
  for b,(_,r) in enumerate(z.sort_values('span').iterrows()):
   hi,lo=r.Contrast.split(' − ');p=r['Model Holm p']
   bracket(xs[sc.index(lo)],xs[sc.index(hi)],top-16-b*32,f"g {r['Paired g']:+.2f}   p {pv(p)}",K if p<=.05 else G,15)
 f.save(('Exposure' if ex else 'Physiology')+'.svg')
pooled(True);pooled()
def strip(x,t,w,s):
 txt(x+w/2,t,s,19,K,700)
 for b in (x,x+w/2+110):ln(b,t-6,b+w/2-110,t-6,K,8)
def periods():
 new(1125,732)
 data=[]
 for i,k in enumerate(keys):
  x=61+i*370;w=303
  txt(x+w/2,29,names[i],20,K,700)
  levels={}
  for h in pers:
   for s in sc:
    for sex in 'FM':
     z=d[(d.scenario==s)&(d.sex==sex)&(d.cluster==h)][k]
     if i==1:z=np.log(z)
     v=z.mean();se=z.sem()
     vs=np.array([v,v-se,v+se])
     if i==1:vs=np.exp(vs)
     levels[h,s,sex]=vs
     data.append([k,h,s,sex,len(z),*vs])
  ts=ticks(list(levels.values()))
  for j,h in enumerate(pers):
   top=90+300*j
   strip(x,top-23,w,h)
   xs,y=axsc(x,top,w,226,ts)
   for xx,s in zip(xs,sc):
    for off,se,c in [(-7,'F',K),(7,'M',P)]:err(xx+off,y,*levels[h,s,se],c,4,5,se=='M')
 for xx,c,label in [(433,K,'Female'),(588,P,'Male')]:
  err(xx,lambda a:a,694,684,704,c,4,5,c==P);txt(xx+17,700,label,17,K,400,'start')
 f.save('Periods.svg');pd.DataFrame(data,columns='key period scenario sex n mean minus_SE plus_SE'.split()).to_csv(dest/'Level summaries.csv',index=False)
periods()
def votesplot(kind):
 if kind==0:
  cols=['tsv','tcv','tpv'];titles=['Thermal sensation (TSV)','Thermal comfort (TCV)','Thermal preference (TPV)']
  cats=[range(-3,4),range(5),range(-3,4)]
  labels=[{-3:'Cold',0:'Neutral',3:'Hot'},{0:'Comfortable',4:'Extremely\nuncomfortable'}, {-3:'Much cooler',0:'No change',3:'Much warmer'}]
 elif kind==1:
  cols=['accept','kss-aachen','sweating'];titles=['Thermal acceptability','Sleepiness','Sweating']
  q['accept']=5-q['thermal-acceptability']
  cats=[range(1,5),range(1,11),range(4)]
  labels=[{1:'Clearly\nunacceptable',4:'Clearly\nacceptable'},{1:'Extremely\nalert',10:'Extremely\nsleepy'},{0:'None',1:'Damp skin',2:'A little',3:'Yes'}]
 else:
  cols=['lighting-satisfaction','thermal-satisfaction','iaq-satisfaction','acoustic-satisfaction','overall-satisfaction','shivering'];titles=['Lighting','Thermal conditions','Air quality','Acoustics','Overall satisfaction','Shivering']
  cats=[range(1,102,25)]*5+[range(4)];labels=[{1:'Very\ndissatisfied',101:'Very\nsatisfied'}]*5+[{0:'None',3:'Yes'}]
 new(1236,[540,420,820][kind])
 for i,k in enumerate(cols):
  x=147+i%3*408;w=245;t=(126 if kind==0 else 71)+400*(i//3)
  txt(x+74,31+400*(i//3),titles[i],20,K,700)
  xs,y=axsc(x,t,w,260,cats[i],0)
  for val,lab in labels[i].items():
   lines=lab.split('\n')
   for j,s in enumerate(lines):txt(x-(49 if kind==2 else 40),y(val)+5+15*(j-(len(lines)-1)/2),s,14,G,400,'end')
  for xx,s in zip(xs,sc):
   z=q.loc[q.scenario==s,k]
   lo,l,m,u,hi=np.percentile(z,[0,25,50,75,100])
   ln(xx,y(lo),xx,y(hi),K,2)
   for v in [lo,hi]:ln(xx-9,y(v),xx+9,y(v),K,2)
   rect(xx-15,y(u),30,max(1,y(l)-y(u)),K)
   ln(xx-16,y(m),xx+16,y(m),P,4);txt(xx,t+309,'n='+str(len(z)),14,G)
  if not kind:
   sub=model[model.Outcome==votes[k]]
   for j,(_,r) in enumerate(selected(sub[sub.Comparison=='Scenario']).iterrows()):
    hi,lo=r.Contrast.split(' − ')
    bracket(xs[sc.index(lo)],xs[sc.index(hi)],t-19-j*35,f"OR {r['Model estimate']:.3f}   p {pv(r['Model Holm p'])}",K if r['Model Holm p']<=.05 else G,15)
   r=sub[sub.Comparison=='Time across scenarios'].iloc[0]
   txt(x+85,491,'Afternoon vs morning',15,G)
   txt(x+85,515,f"OR {r['Model estimate']:.2f}   p {pv(r['Model Holm p'])}",17,K,700)
 f.save(['Votes','Additional','Context'][kind]+'.svg')
for kind in range(2):votesplot(kind)
def legend(cx,t):
 for j,c in enumerate(C):
  x=cx-187+j*110
  ln(x-16,t,x+16,t,c,2.4);point(x,t,c,4,j%2)
  txt(x+24,t+6,sc[j],17,K,700,'start')
new(1125,545)
for i,k in enumerate(keys):
 x=61+i*370;w=303
 txt(x+w/2,36,names[i],20,K,700)
 values,within,*_=a.module(16).estimate(d,k)
 vs=np.array(list(values.values())).reshape(4,2,3)
 if i==1:vs=np.exp(vs);within=np.exp(within)
 sub=model[(model.Outcome==phys[k])&(model.Comparison=='Time within scenario')]
 assert np.allclose(within[:,0],sub['Model estimate'])
 xs,y=axsc(x,76,w,245,ticks(vs))
 for j,xx in enumerate(xs):
  for b,c in enumerate([K,P]):err(xx+(-8 if b==0 else 8),y,*vs[j,b],c,5,6,b==1)
 txt(x+w/2,393,'Afternoon vs morning',17,K,700)
 for _,r in selected(sub).iterrows():
  xx=xs[sc.index(r.Contrast)]
  txt(xx,424,f"g {r['Paired g']:+.2f}",15,G,700);txt(xx,447,'p '+pv(r['Model Holm p']),15,G)
for xx,c,label in [(420,K,'Morning'),(587,P,'Afternoon')]:
 err(xx,lambda a:a,505,495,515,c,4,5,c==P);txt(xx+17,511,label,17,K,400,'start')
f.save('Model-periods.svg')
new(1100,145)
for x,w,t,info,col in [(20,227,'Setup and rest','30 min',K),(247,305,'Morning exposure','3 hours',K),(552,212,'Lunch','90 min',K),(764,310,'Afternoon exposure','3 hours',P)]:
 rect(x,62,w-7,10,col);txt(x+w/2,43,t,21,K,700);txt(x+w/2,104,info,20,K)
f.save('Schedule.svg')

results=pd.read_csv(dest/'contrasts_30.csv')
split=pd.read_csv(dest/'subgroups.csv')
keys=['skin-temp-wrist-smooth','eda_us','hr-clean']
titles=['Wrist temperature change (°C)','Tonic EDA change (µS)','Heart rate change (bpm)']
def timeaxis(x,t,w,h,ts,ref=0):
 y=axis(x,t,w,h,ts,ref)
 xs=x+(np.arange(6)+.5)*w/6
 for j,xx in enumerate(xs):
  txt(xx,t+h+25,f'{30*j}–{30*j+29}',15)
 return y,xs
for period in ['Pooled',*pers]:
 new(1210,1040)
 for i,k in enumerate(keys):
  top=44+i*314
  txt(350,top,titles[i],22,K,700)
  z=results[(results.kind=='Within-session change')&(results.signal==k)]
  z=z[z.period.isin([period] if period=='Pooled' else pers)]
  y,xs=timeaxis(71,top+29,568,192,ticks(z[['low','high']].values))
  txt(931,top,'Last minus first half-hour',20,K,700)
  for xx,lab in [(874,'Change [95% CI]'),(1048,'Paired g'),(1151,'Holm p')]:txt(xx,top+44,lab,17,G,700)
  ln(694,top+55,1192,top+55,L)
  for j,s in enumerate(sc):
   sub=z[(z.period==period)&(z.contrast==s)].sort_values('start')
   assert len(sub)==6
   for b,r in enumerate(sub.itertuples()):
    xx=xs[b]+(j-1.5)*10
    if b:ln(px,py,xx,y(r.model),C[j],2.4)
    err(xx,y,r.model,r.low,r.high,C[j],4.6,4.2,j%2)
    px=xx;py=y(r.model)
   row=sub.iloc[-1];yy=top+88+43*j
   point(707,yy-6,C[j],5,j%2);txt(736,yy,s,18,K,700)
   txt(874,yy,f"{row.model:+.2f} [{row.low:.2f}, {row.high:.2f}]",17)
   txt(1048,yy,"0.00" if abs(row["Paired g"])<0.005 else f"{row['Paired g']:+.2f}",18,K,700 if abs(row['Paired g'])>=.5 else 400)
   txt(1151,yy,pv(row.holm),18,K,700 if row.holm<=.05 else 400)
  txt(352,top+276,'Elapsed minutes',16,G)
 legend(596,1001)
 f.save('Changes-'+period+'.svg')
for i,k in enumerate(keys):
 new(1440,800)
 z=split[split.signal==k]
 ts=ticks(np.r_[0,(z['mean']-z.se).values,(z['mean']+z.se).values])
 txt(720,37,'Absolute tonic EDA (µS)' if i==1 else titles[i],25,K,700)
 for j,(se,h) in enumerate((('F','Morning'),('F','Afternoon'),('M','Morning'),('M','Afternoon'))):
  x=65+710*(j%2);top=88+335*(j//2);w=640
  strip(x,top,w,('Female' if se=='F' else 'Male')+'   /   '+h)
  y,xs=timeaxis(x,top+26,w,232,ts)
  for idx,s in enumerate(sc):
   u=z[(z.sex==se)&(z.period==h)&(z.scenario==s)].sort_values('minute')
   assert len(u)==6
   for b,(_,r) in enumerate(u.iterrows()):
    xx=xs[b]+(idx-1.5)*10
    v=r['mean']
    if b:ln(px,py,xx,y(v),C[idx],2.6)
    err(xx,y,v,v-r.se,v+r.se,C[idx],4.5,4,idx%2)
    px=xx;py=y(v)
 legend(720,759)
 f.save('Split-'+str(i)+'.svg')
