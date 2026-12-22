from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import math
"""Run with the project's analysis environment from the repository root."""



import numpy as np
import pandas as pd
from scipy.stats import probplot

def choose_font(bold):
    for font in (("arialbd.ttf","LiberationSans-Bold.ttf","DejaVuSans-Bold.ttf") if bold else ("arial.ttf","LiberationSans-Regular.ttf","DejaVuSans.ttf")):
        try:
            ImageFont.truetype(font, 12)
            return font
        except OSError:
            pass
    raise OSError("Install Arial or Liberation Sans to render figures")

from paper import load,a
d,q,fr=load()
results=[]
diag=pd.read_csv("results/session/session_diagnostics.csv")
for i,k in enumerate(["skin-temp-wrist-smooth","eda_tonic","device","rmssd"]):
 z=d.dropna(subset=[k]).copy()
 x=np.array([a.mixed.row(s,int(p=="Afternoon"),v,True) for s,p,v in zip(z.scenario,z.cluster,z.order)])
 y=z[k].to_numpy()
 if i in (1,3):y=np.log(y)
 u=z["part-id"].to_numpy()
 v=z.visit.to_numpy()
 b,c,sd=a.mixed.gaussian(x,y,u,v)
 np.testing.assert_allclose(sd,diag.iloc[i,3:6].astype(float),atol=1e-5)
 V=sd[0]**2*np.equal.outer(u,u)+sd[1]**2*np.equal.outer(v,v)+sd[2]**2*np.eye(len(y))
 e=sd[2]**2*np.linalg.solve(V,y-x@b)
 r=e/e.std(ddof=1)
 spread=pd.Series(e).groupby(z.scenario.to_numpy()).std()
 print(k,len(y),spread.round(3).to_dict(),np.round([min(r),max(r)],2))
 xx,yy=probplot(r,fit=False)
 z["raw"]=y
 z["res"]=r
 points=[]
 for s,g in z.groupby("scenario"):
  obs=g.groupby("part-id").raw.mean().to_numpy()
  points.append([np.sort(np.exp(obs) if i in (1,3) else obs).tolist(),np.sort(g.res).tolist()])
 results.append([points,xx.tolist(),yy.tolist(),spread.tolist()])





src=Path("results/Figures")
D=results
img=Image.new("RGB",(3000,2390),"white")
b=ImageDraw.Draw(img)
navy='#183748'
colors=['#232028','#007e7b','#bb7100','#e91858']
def label(x,y,t,size=40,bold=False,anchor='mm'):
 b.text((x,y),str(t),font=ImageFont.truetype(choose_font(bold),size),fill=navy,anchor=anchor)
def dot(x,y,c,r=10):
 b.ellipse((x-r,y-r,x+r,y+r),fill=c)
for row,heading in enumerate(['A   Participant averages by configuration','B   Conditional residuals by configuration','C   Normal quantiles (horizontal) and ordered residuals (vertical)']):
 y=790*row
 label(12,y+36,heading,49,True,'lm')
 for j,(points,q,z,sd) in enumerate(D):
  left=750*j+118
  label(left+290,y+133,['Wrist (°C)','Tonic EDA (µS)','Heart rate (bpm)','RMSSD (ms)'][j],45,True)
  ticks=[[-4,-2,0,2,4],[31,32,33,34,35,36,37],[.1,.3,1,3,10,30],[60,65,70,75,80,85],[20,40,60,80]][0 if row else j+1]
  scale=math.log if row==0 and j==1 else float
  def Y(v):return y+659-460*(scale(v)-scale(ticks[0]))/(scale(ticks[-1])-scale(ticks[0]))
  for k in ticks:
   label(left-21,Y(k),k,39,False,'rm')
   b.line((left,Y(k),left+580,Y(k)),fill='#94a6ad' if k==0 else '#e0eaef',width=3)
  if row<2:
   for s,pt in enumerate(points):
    mid=left+73+145*s
    label(mid,y+712,'T'+str(s+1))
    seen=[]
    for val in pt[row]:
     for dx in [0,-23,23,-46,46,-59,59]:
      if all((px-mid-dx)**2+(py-Y(val))**2>440 for px,py in seen):break
     dot(mid+dx,Y(val),colors[s])
     seen.append((mid+dx,Y(val)))
  else:
   def X(v):return left+290+v*94
   b.line((X(-3),Y(-3),X(3),Y(3)),fill=colors[3],width=5)
   for k in [-2,0,2]:label(X(k),y+712,k)
   for x,v in zip(q,z):dot(X(x),Y(v),navy,8)
img.save(src/'Figure-S8.png')
