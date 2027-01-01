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
z=np.degrees(np.arcsin(T[:,2]))
Q=[T,grid(8,4),four(144,1.25),H,T[z<15],T[(z>=15)&(z<=60)],T[z>60],four(8,0),four(8,22.5),four(144,0)]
for f in ['move.csv','validation/move.csv']:
 out=[]
 for x in np.loadtxt(f,delimiter=',',skiprows=1):
  az,el,r=x[1:5],x[5:9],x[9:13]
  E=[np.degrees(np.arctan(np.tan(np.radians(el))+j*.2/r)) for j in np.vstack([np.zeros(4),np.eye(4)])]
  c=int(x[29]);a=1+np.diag(np.array(E[1:])-el).argmax()
  out.append([score(az,E[c],t)-score(az,E[a],t) if c!=a else 0 for t in Q])
 y=np.array(out);y=np.c_[y,y[:,8]-y[:,7]]
 w=np.random.default_rng(719).multinomial(128,np.ones(128)/128,10000)/128
 print(np.c_[y.mean(0),np.quantile(w@y,[.025,.975],axis=0).T].round(5))
