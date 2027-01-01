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
for f in ['move.csv','validation/move.csv']:
 out=[]
 for x in np.loadtxt(f,delimiter=',',skiprows=1):
  az,el,r=x[1:5],x[5:9],x[9:13]
  E=[np.degrees(np.arctan(np.tan(np.radians(el))+j*.2/r)) for j in np.vstack([np.zeros(4),np.eye(4)])]
  c=int(x[29]);a=1+np.diag(np.array(E[1:])-el).argmax()
  if c!=a:out.append(evaluate(az,E[c])-evaluate(az,E[a]))
 for y in np.array(out).transpose(1,0,2):
  z=y[:,:576].reshape(-1,4,144).mean(1);ref=z.mean(1);h=y[:,576:].mean(1)
  print(len(z),ref.mean()*len(z)/128,h.mean()*len(z)/128,(h*ref<0).sum(),np.min(abs(ref)))
  for n in [8,16,24,48]:
   q=z.reshape(len(z),n,-1).mean(1)
   if n==8: print("margin",((q.min(1)<-.05)&(q.max(1)>.05)).sum())
   print(n,((q.min(1)<0)&(q.max(1)>0)).sum(),(q*ref[:,None]<0).sum(),q.size,abs(q-ref[:,None]).mean(),q.mean(0).min()*len(z)/128,q.mean(0).max()*len(z)/128)
