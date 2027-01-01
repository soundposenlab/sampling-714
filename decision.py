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
def four(n,p):
 return np.array([g.unit(a+p,b) for b in [15,30,45,60] for a in np.arange(n)*360/n])
H=np.array([g.unit(a,b) for b,u,v in [(15,90,132.5),(30,90,132.5),(45,90,137.5),(60,85,135)] for a in [0,45,u,v,180,360-v,360-u,315]])
P=np.vstack([four(144,0),H])
def Y(x):return np.c_[np.ones(len(x)),x]
def evaluate(az,e):
 L=g.layout(0,[0]*4);L[7:]=[g.unit(u,v) for u,v in zip(az,e)]
 g.faces=sorted(tuple(sorted(map(int,x))) for x in ConvexHull(L).simplices if max(x)>6)
 assert np.linalg.matrix_rank(Y(L))==4
 return np.array([g.err(G**2@L,P) for G in [g.gains(L,P),Y(P)@np.linalg.pinv(Y(L))]])
from itertools import combinations
P=np.vstack([four(144,0),four(720,.25)])
rows=[]
for f in ['move.csv','validation/move.csv']:
 for x in np.loadtxt(f,delimiter=',',skiprows=1):
  az,el,r=x[1:5],x[5:9],x[9:13]
  E=[np.degrees(np.arctan(np.tan(np.radians(el))+j*.2/r)) for j in np.eye(4)]
  R=np.array([evaluate(az,e) for e in E]).transpose(1,0,2)
  vals=[]
  for y in R:
   z=y[:,:576].reshape(4,4,144).mean(1);ref=y[:,576:].mean(1)
   q=z.reshape(4,8,18).mean(1)
   dif=np.array([u-v for u,v in combinations(q,2)])
   vals.append(np.mean((dif.min(1)<0)&(dif.max(1)>0)))
   for n in [8,48]:
    grid=z.reshape(4,n,-1).mean(1)
    assert np.diff(np.sort(grid,axis=0),axis=0)[0].min()>1e-10 and np.diff(sorted(ref))[0]>1e-10
    loss=ref[grid.argmin(0)]-ref.min()
    vals.extend([(loss>0).mean(),loss.mean()])
  rows.append(vals)
x=np.array(rows);np.savetxt('decision.csv',x,delimiter=',')
rng=np.random.default_rng(720)
w=np.hstack([rng.multinomial(128,np.ones(128)/128,10000) for _ in range(2)])/256
x=np.c_[x,x[:,0]-x[:,5],x[:,1]-x[:,3],x[:,2]-x[:,4]]
print(np.c_[x.mean(0),np.quantile(w@x,[.025,.975],axis=0).T].round(6))
