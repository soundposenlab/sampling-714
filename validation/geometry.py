"""Portable 7.1.4 geometric benchmark. Python 3 + numpy. Angles in degrees."""
import numpy as np, csv
def unit(a,e):
    a,e=np.radians([a,e])
    return [np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)]
def layout(h,d):
    return np.array([unit(a,0) for a in [0,30,100-h,145,-145,-100,-30]]+
                    [unit(a,45-x) for a,x in zip([45,135,-135,-45],d)])
# fixed connectivity, upper diagonal 7-9
faces=[(0,1,7),(1,2,7),(2,7,8),(2,3,8),(3,4,8),(4,8,9),
       (4,5,9),(5,9,10),(5,6,10),(6,0,10),(0,7,10),(7,8,9),(7,9,10)]
def norm(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def err(x,y):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(x,y),axis=1),(x*y).sum(1)))
def gains(L,T):
    G=np.zeros((len(T),11))
    for f in faces:
        x,y,z=L[list(f)]
        b=T@np.stack([np.cross(y,z),np.cross(z,x),np.cross(x,y)]).T/np.dot(x,np.cross(y,z))
        ok=(b>=-1e-10).all(1)&(G.sum(1)==0)
        G[np.ix_(ok,f)]=np.maximum(0,b[ok])
    assert (G.sum(1)>0).all()
    return norm(G)
def run():
    grid=[(a,e) for e in [0,15,30,45,60,75] for a in range(-180,180,5)]
    T=np.array([unit(*p) for p in grid])
    B=layout(0,[0]*4); G=gains(B,T)
    with open('directions.csv','w',newline='') as out:
        w=csv.writer(out);w.writerow('case az el fixed_v adaptive_v fixed_e adaptive_e adaptive_r'.split())
        for name,h,d in [('L0',0,[0]*4),('L1',20,[0]*4),('L2a',0,[30,0,0,0]),('L2b',0,[30]*4),('L3',20,[30]*4)]:
            L=layout(h,d);A=gains(L,T)
            ve,v2,ee,e2=[err(norm(g**p@L),T) for p in [1,2] for g in [G,A]]
            r=np.linalg.norm(A**2@L,axis=1)
            print(v2.max(),r.max(),grid[v2.argmax()])
            assert v2.max()<1e-7 and (r<=1+1e-9).all()
            for p,*v in zip(grid,ve,v2,ee,e2,r):w.writerow([name,*p,*v])
            print(name, np.round([ve.mean(),ve.max(),ee.mean(),e2.mean(),np.percentile(e2,95),r.mean(),r.min()],3),
                  (e2>ee+1e-7).sum(),(e2<ee-1e-7).sum(),np.round(e2.reshape(6,-1).mean(1),2))
if __name__=='__main__':run()
