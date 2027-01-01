import numpy as np
import matplotlib.pyplot as plt
x=np.loadtxt('move.csv',delimiter=',',skiprows=1)
e=x[:,5:9];r=x[:,9:13]
t=x[:,18:23];h=x[:16,23:28];l,c,b=x[:,28:].astype(int).T
a=1+(np.degrees(np.arctan(np.tan(np.radians(e))+.2/r))-e).argmax(1)
I=np.arange(len(x));q=t[I,c]
fig,ax=plt.subplots(figsize=(7,3.5))
for j,(name,k) in enumerate(zip(['No move','Lowest elevation','Largest angle gain','Coarse search','Fine-grid minimum'],[0*I,l,a,c,b])):
 y=t[I,k];print(name,y.mean(),(y-t[I,b]).mean(),sum(y>t[:,0]+1e-7),sum(y>q+1e-7),sum(y<q-1e-7),sum(k==b))
 z=np.sort(y-t[I,b]);ax.plot(z,(1+I)/128,label=name,lw=2)
print('hold',sum(c==0),sum(b==0),'diff',np.max(abs(t[:16]-h)),sum(h.argmin(1)==b[:16]),'worst',max(q-t[I,b]),'median',np.median(t[:,0]-q))
ax.set(xlabel='Excess mean angular error over best candidate (deg)',ylabel='Cumulative fraction',ylim=(0,1.04));ax.legend(frameon=False);ax.spines[['right','top']].set_visible(False);fig.tight_layout();fig.savefig('move.png',dpi=240)
import csv
with open('threshold.csv','w') as f:
 w=csv.writer(f);w.writerow(['threshold','coarse_move','test_move','extra_moves','missed_moves'])
 for p in [.1,.2,.3,.4,.5]:
    d=x[:,13:18];u=d[:,0]-d.min(1)>p;v=t[:,0]-t.min(1)>p
    w.writerow([p,sum(u),sum(v),sum(u&~v),sum(v&~u)])
