import numpy as np, geometry as g,csv
from scipy.spatial import ConvexHull
def grid(n,m):
 a,z=np.meshgrid(np.radians(-180+(np.arange(n)+.5)*360/n),(np.arange(m)+.5)/m)
 return np.stack([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z],-1).reshape(-1,3)
C=grid(36,10);T=grid(144,40);D=grid(360,100)
def score(az,el,t):
 L=g.layout(0,[0]*4);L[7:]=[g.unit(x,y) for x,y in zip(az,el)]
 g.faces=sorted(tuple(sorted(map(int,x))) for x in ConvexHull(L).simplices if max(x)>6)
 A=g.gains(L,t)
 assert g.err(A@L,t).max()<1e-7
 return g.err(A**2@L,t).mean()
rng=np.random.default_rng(71401)
with open('move.csv','w') as f:
 w=csv.writer(f);w.writerow(['id']+[k+str(i) for k in ['az','el','distance'] for i in range(4)]+[k+str(i) for k in ['coarse','test','fine'] for i in range(5)]+['lowest','choice','best'])
 for n in range(128):
    az=np.array([45,135,-135,-45])+rng.uniform(-12,12,4)
    el=rng.uniform(15,45,4);r=rng.uniform(.8,2,4)
    E=[np.degrees(np.arctan(np.tan(np.radians(el))+x*.2/r)) for x in np.vstack([np.zeros(4),np.eye(4)])]
    c,t,h=[[score(az,e,q) for e in E] if n<16 or q is not D else [np.nan]*5 for q in [C,T,D]]
    w.writerow([n,*az,*el,*r,*c,*t,*h,np.argmin(el)+1,np.argmin(c),np.argmin(t)])
