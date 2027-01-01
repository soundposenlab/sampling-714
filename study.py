import numpy as np,geometry as g,csv
import matplotlib.pyplot as plt
from itertools import product
base=g.faces.copy()
cases={'L0':(0,[0]*4),'L1':(20,[0]*4),'L2a':(0,[30,0,0,0]),'L2b':(0,[30]*4),'L3':(20,[30]*4)}
def grid(n):
    a,z=np.meshgrid(np.arange(-179.5,180), (np.arange(n)+.5)/n)
    return np.array([g.unit(i,j) for i,j in zip(a.flat,np.degrees(np.arcsin(z)).flat)])
def model(L,T,F):
    A=g.gains(L,T);P=g.norm(np.sqrt(A))
    v,e=lambda x:g.err(x@L,T),lambda x:g.err(x**2@L,T)
    R=lambda x:np.linalg.norm(x**2@L,axis=1)
    assert max(v(A).max(),e(P).max())<1e-7
    assert np.all(R(P)*T[:,2]<=L[:,2].max()+1e-9)
    return np.stack([e(F),e(A),R(A),v(P),R(P)],axis=1)
with open('summary.csv','w') as f:
 w=csv.writer(f);w.writerow('grid case F_e A_e A_r P_v P_r'.split())
 for n in [0,50,100,200]:
    T=grid(n) if n else np.array([g.unit(a,b) for b in range(0,90,15) for a in range(-180,180,5)])
    F=g.gains(g.layout(0,[0]*4),T)
    for k,params in cases.items():
        M=model(g.layout(*params),T,F)
        if not n:
            w.writerow(['legacy',k,*M.mean(0)])
            m=np.average(M,0,weights=np.sqrt(1-T[:,2]**2))
        else:m=M.mean(0)
        print(n,k,m.round(5))
        w.writerow([n or 'cos',k,*m])
        if n==100:
            np.savez_compressed(k+'.npz',xyz=T,metrics=M)
            if k=='L2b':print('worse',np.mean(M[:,1]>M[:,0]+1e-7))
T=grid(100); F=g.gains(g.layout(0,[0]*4),T)
rows=[]
for diag in [0,1]:
 g.faces=base if not diag else base[:-2]+[(7,8,10),(8,9,10)]
 for d in product([0,30],repeat=4):
    m=model(g.layout(0,d),T,g.gains(g.layout(0,[0]*4),T)).mean(0)
    rows.append([diag,*d,sum(d)//30,*m])
with open('factorial.csv','w') as f:
 w=csv.writer(f);w.writerow('diag U0 U1 U2 U3 count F_e A_e A_r P_v P_r'.split());w.writerows(rows)
r=np.array(rows)
for i in range(5):
 x=r[r[:,5]==i,7];print(i,x.min(),x.max())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(i):
 plt.tight_layout();plt.savefig('Fig%d.png'%i,dpi=280,bbox_inches='tight');plt.close()
fig,ax=plt.subplots(2,3,figsize=(9,4.5),layout='constrained')
for j,k in enumerate(['L0','L2a','L2b']):
 M=np.load(k+'.npz')['metrics']
 for i in range(2):
    a=ax[i,j];p=a.imshow(M[:,1+i].reshape(100,360),origin='lower',extent=(-180,180,0,1),aspect='auto',vmin=0,vmax=[32,1][i],cmap=['magma','viridis'][i])
    a.set_xticks([-135,0,135]);a.set_yticks([0,.5,1])
    if j==0:a.set_ylabel('sin(elevation)')
    if i==0:a.set_title(k)
    else:a.set_xlabel('Azimuth (deg)')
    if j==2:fig.colorbar(p,ax=ax[i,:],label=['Energy error (deg)','Energy magnitude'][i])
fig.savefig('Fig1.png',dpi=280);plt.close()
fig,ax=plt.subplots(1,2,figsize=(8,3.2))
for a,col,label in zip(ax,[7,8],['Mean energy error (deg)','Mean energy magnitude']):
 for j in [0,1]:
    u=r[r[:,0]==j];a.scatter(u[:,5]+(j-.5)*.13,u[:,col],color=['#176d82','#c45025'][j],marker=['o','x'][j],label=['U0–U2','U1–U3'][j])
 a.set(xticks=range(5),xlabel='Number of lowered loudspeakers',ylabel=label);a.grid(axis='y',alpha=.25)
ax[0].legend(frameon=False);save(2)
fig,ax=plt.subplots(figsize=(7,3.4))
for k,c in zip(['L0','L2a','L2b'],['#233654','#1b887b','#cc5025']):
 m=np.load(k+'.npz')['metrics'][:,4].reshape(100,-1)
 b=np.degrees(np.arcsin((np.arange(100)+.5)/100))
 ax.plot(b,m.mean(1),label=k,color=c)
ax.plot(b,np.minimum(1,np.sin(np.radians(15))/np.sin(np.radians(b))),'k--',label='15° upper bound')
ax.set(xlabel='Target elevation (deg)',ylabel='Mean energy magnitude',ylim=(0,1.08));ax.legend(ncol=2,frameon=False);save(3)
