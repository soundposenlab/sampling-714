import geometry as g
import numpy as np
for alt in [False,True]:
    if alt:g.faces[-2:]=[(7,8,10),(8,9,10)]
    T=np.array([g.unit(a,e) for e in [0,15,30,45,60,75] for a in range(-180,180,5)])
    for n in [1,4]:
        for delta in (0,10,20,30):
            L=g.layout(0,[delta]*n+[0]*(4-n))
            A=g.gains(L,T)
            assert np.max(g.err(g.norm(A@L),T))<1e-7
            e=g.err(g.norm(A**2@L),T)
            print(alt,n,delta,round(e.mean(),3),round(np.mean(e[72:]),3))
