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
rng=np.random.default_rng(71402)
u=np.random.default_rng(721).random(18)
P=np.vstack([four(720,.25)]+[four(n,v*360/n) for n in [8,48] for v in u])
out=[]
for i in range(128):
 az=np.array([45,135,-135,-45])+rng.uniform(-12,12,4)
 el=rng.uniform(15,45,4);r=rng.uniform(.8,2,4)
 E=[np.degrees(np.arctan(np.tan(np.radians(el))+j*.2/r)) for j in np.eye(4)]
 R=np.array([evaluate(az,e) for e in E]).transpose(1,0,2)
 v=[]
 for y in R:
  ref=y[:,:2880].mean(1)
  for p in [y[:,2880:3456],y[:,3456:]]:
   q=p.reshape(4,18,-1).mean(2)
   assert np.diff(np.sort(q,axis=0),axis=0)[0].min()>1e-10 and np.diff(sorted(ref))[0]>1e-10
   loss=ref[q.argmin(0)]-ref.min()
   v.extend([(loss>0).sum(),loss.mean()])
 out.append(v)
x=np.array(out);np.savetxt('holdout.csv',x,delimiter=',')
print(x.sum(0),x.mean(0))
print((x[:,0]-x[:,2]).mean()/18)
