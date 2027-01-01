import numpy as np,geometry as g,h5py,csv
from scipy.spatial import ConvexHull,cKDTree
from scipy.stats import spearmanr
from pathlib import Path
x=np.loadtxt('move.csv',delimiter=',',skiprows=1)
T=np.array([g.unit(a,b) for b,u,v in [(15,90,132.5),(30,90,132.5),(45,90,137.5),(60,85,135)] for a in [0,45,u,v,180,360-v,360-u,315]])
def cues(H):
    f=np.arange(129)*187.5
    p=abs(H)**2
    m=p[:,:,(f>=2000)&(f<=8000)].sum(-1)
    ild=10*np.log10(m[:,0]/m[:,1])
    # 256-sample periodic low-frequency cross correlation, 8x interpolation
    cc=np.fft.irfft((H[:,0]*H[:,1].conj())*(f<=1500),n=2048)
    lag=np.arange(-384,385)
    itd=lag[cc[:,lag].argmax(1)]*1e6/(48000*8)
    s=10*np.log10(np.maximum(1e-20,p[:,:,(f>=4000)&(f<=12000)]))
    return itd,ild,s-s.mean(-1,keepdims=True)
def score(A,B):
 return [np.mean(abs(A[0]-B[0])),np.mean(abs(A[1]-B[1])),np.sqrt(np.mean((A[2]-B[2])**2,axis=(1,2))).mean()]
layouts=[]
for row in x:
 az,el,r=row[1:5],row[5:9],row[9:13]
 for act in range(5):
    E=np.degrees(np.arctan(np.tan(np.radians(el))+.2*(np.arange(1,5)==act)/r))
    L=g.layout(0,[0]*4);L[7:]=[g.unit(a,b) for a,b in zip(az,E)]
    g.faces=sorted(tuple(sorted(map(int,v))) for v in ConvexHull(L).simplices if max(v)>6)
    G=g.gains(L,T);assert g.err(G@L,T).max()<1e-7
    layouts.append((L,G))
with open('held.csv','w') as out:
 w=csv.writer(out);w.writerow(['nh','case','action','neighbors','ITD_us','ILD_dB','spectral_dB'])
 for n in [14,15,16,17]:
    with h5py.File('../inputs/ari/hrtf_nh%s.sofa'%n) as h:
        assert np.max(abs(h['Data.Delay'][:]))==0
        H=np.fft.rfft(h['Data.IR'][:],axis=2);P=h['SourcePosition'][:]
        tree=cKDTree(np.array([g.unit(a,b) for a,b,_ in P]))
        d,i=tree.query(T);print(n,d.max())
        if d.max()>1e-6:continue
        ref=cues(H[i])
        for j,(L,G) in enumerate(layouts):
            d,i=tree.query(L,k=4);b=np.maximum(d,1e-10)**-2;b/=b.sum(1,keepdims=True)
            for k,R in [(1,H[i[:,0]]),(4,(b[:,:,None,None]*H[i]).sum(1))]:
                Z=(G@R.reshape(11,-1)).reshape(32,2,-1)
                w.writerow([n,j//5,j%5,k,*score(cues(Z),ref)])
