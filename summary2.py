import numpy as np,matplotlib.pyplot as plt
x=np.loadtxt('move.csv',delimiter=',',skiprows=1)
e=x[:,5:9];r=x[:,9:13];I=np.arange(128)
a=1+(np.degrees(np.arctan(np.tan(np.radians(e))+.2/r))-e).argmax(1)
l,c,b=x[:,28:].astype(int).T
z=np.loadtxt('binaural.csv',delimiter=',',skiprows=1)[:,4:].reshape(8,128,5,2,3)
fig,ax=plt.subplots(1,3,figsize=(9,3.7))
for k in [0,1]:
 m=z[:,:,:,k,:]
 for j in [I*0,l,a,c,b]:print(k,m[:,I,j].mean((0,1)).round(5))
 for j in [I*0,a]:
    d=m[:,I,c]-m[:,I,j];print('diff',d.mean((0,1)),(d.mean(0)<-1e-8).sum(0),(d.mean(0)>1e-8).sum(0),(d.mean(1)<0).sum(0))
    for i in range(3):
        p=(0 if j.max()==0 else 3)+k
        ax[i].scatter(p+np.linspace(-.16,.16,8),d.mean(1)[:,i],s=20,color=['#B75A39','#146F79'][k])
        ax[i].plot([p-.27,p+.27],[d.mean((0,1))[i]]*2,color='black')
 print('best',(m.mean(0).argmin(1)==c[:,None]).sum(0))
for i,t in enumerate(['ITD (µs)','ILD (dB)','Spectral shape (dB)']):
 ax[i].set_title(t);ax[i].axhline(0,color='grey',ls='--');ax[i].set_xticks([0,1,3,4],['NN','IDW','NN','IDW']);ax[i].set_xlabel('vs. stay      vs. angle gain');ax[i].spines[['top','right']].set_visible(False)
fig.tight_layout();fig.savefig('Fig5.png',dpi=240)
