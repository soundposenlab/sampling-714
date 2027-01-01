import numpy as np
from scipy.spatial import ConvexHull
import geometry as g
x=np.loadtxt('move.csv',delimiter=',',skiprows=1)
T=np.array([g.unit(a,b) for b,u,v in [(15,90,132.5),(30,90,132.5),(45,90,137.5),(60,85,135)] for a in [0,45,u,v,180,360-v,360-u,315]])
def score(az,el):
 L=g.layout(0,[0]*4);L[7:]=[g.unit(a,b) for a,b in zip(az,el)]
 g.faces=sorted(tuple(sorted(map(int,f))) for f in ConvexHull(L).simplices if max(f)>6)
 G=g.gains(L,T)
 return g.err(G**2@L,T).mean()
y=[]
for row in x:
 az,e,r=row[1:5],row[5:9],row[9:13]
 y.append([score(az,np.degrees(np.arctan(np.tan(np.radians(e))+p*.2/r))) for p in np.vstack([np.zeros(4),np.eye(4)])])
y=np.array(y)
e=x[:,5:9];r=x[:,9:13];I=np.arange(128)
a=1+(np.degrees(np.arctan(np.tan(np.radians(e))+.2/r))-e).argmax(1)
c=x[:,29].astype(int);t=x[:,18:23]
m=np.concatenate([np.loadtxt(f+'.csv',delimiter=',',skiprows=1)[:,4:].reshape(-1,128,5,2,3) for f in ('binaural','held')])
assert m.shape[0]==12
print('matches',sum(c==t.argmin(1)),sum(c==a))
rng=np.random.default_rng(719)
wb=rng.multinomial(128,np.ones(128)/128,10000)/128
wp=rng.multinomial(12,np.ones(12)/12,10000)/12
for name,b in [('stay',0*I),('angle',a),('32target',y.argmin(1))]:
 print(name)
 for q in [t,y]:
    d=q[I,c]-q[I,b];print('geo',d.mean(),np.quantile(wb@d,[.025,.975]))
 for k in [1,0]:
    d=m[:,I,c,k]-m[:,I,b,k]
    out=np.column_stack([(wp@d[:,:,j]*wb).sum(1) for j in range(3)])
    print(k,d.mean((0,1)),np.quantile(out,[.025,.975],axis=0))
np.savetxt('matched.csv',y,delimiter=',')
