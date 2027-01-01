"""Run beside geometry.py. NumPy and SciPy required."""
import numpy as np, geometry as g,csv
from scipy.spatial import ConvexHull
from itertools import product
a,z=np.meshgrid(np.radians(np.arange(-179.5,180)),(np.arange(100)+.5)/100)
T=np.stack([np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z],-1).reshape(-1,3)
base=g.faces.copy()
def calc(f):
    g.faces=f
    A=g.gains(L,T)
    assert max(g.err(A@L,T))<1e-7
    return g.err(A**2@L,T).mean()
with open('hull_check.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['lowering_U0_to_U3','v6_02','v6_13','hull','upper_faces','other_faces_changed','coplanar_upper'])
 for d in product([0,30],repeat=4):
    L=g.layout(0,d)
    hull=ConvexHull(L)
    f=sorted(tuple(sorted(map(int,x))) for x in hull.simplices if max(x)>6)
    top=[x for x in f if min(x)>=7]
    tie=np.linalg.matrix_rank(L[8:]-L[7])<3
    vals=[calc(base),calc(base[:-2]+[(7,8,10),(8,9,10)]),calc(f)]
    changed=sum(x not in base for x in f if min(x)<7)
    w.writerow([str(d),*vals,str(top),changed,tie])
    print(d,np.round(vals,4),changed,tie)
