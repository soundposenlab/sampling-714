import numpy as np,h5py,matplotlib.pyplot as plt
H=[]
for x in ['-0.25','0.0','0.25']:
 f=h5py.File('inputs/room/HL01W_'+x+'X_0.0Y.sofa')
 assert f['Data.IR'].shape==(5,7,96000)
 h=f['Data.IR'][:,6,:]
 F=np.fft.rfftfreq(96000,1/48000);P=abs(np.fft.rfft(h))**2
 H.append(10*np.log10(np.stack([P[:,(F>=fc/2**(1/6))&(F<fc*2**(1/6))].sum(1) for fc in 1000*2**(np.arange(-6,10)/3)],1)))
D=np.array(H)[[0,2]]-H[1];D-=D.mean(-1,keepdims=True)
E=np.sqrt((D**2).mean(-1));print(E,E.mean(1),E.mean())
fig,ax=plt.subplots(1,2,figsize=(9,3.7))
for e,c,l in zip(E,['#00726e','#bc5930'],['−0.254 m','+0.229 m']):
 ax[0].plot(range(1,6),e,'o-',c=c,label=l)
ax[0].set(xticks=range(1,6),xlabel='Source number',ylabel='Spectral change (dB RMS)',ylim=(0,E.max()+1));ax[0].legend(frameon=False)
x=np.loadtxt('move.csv',delimiter=',',skiprows=1);e=x[:,5:9];r=x[:,9:13];az=np.radians(x[:,1:5]);X=r*np.cos(az);Y=r*np.sin(az);Z=1.2+r*np.tan(np.radians(e));a=(np.degrees(np.arctan(np.tan(np.radians(e))+.2/r))-e).argmax(1);c=x[:,29].astype(int)-1
ok=(np.maximum(abs(X),abs(Y)).max(1)<1.65)&(Z.max(1)<=2.2)
print('ok',ok.sum())
for diff in [True,False]:
 ids=np.where(ok&((c!=a)==diff))[0];print('count',len(ids))
 for i in ids[:3]:print(i,c[i],a[i],np.stack([X[i],Y[i],Z[i]],1).round(3).tolist())
i=np.where(ok&(c!=a))[0][0]
for j in range(4):
 ax[1].scatter(Y[i,j],X[i,j],s=65,color='#00726e');ax[1].annotate('U'+str(j),(Y[i,j],X[i,j]),xytext=((6,-14) if j==3 else (6,5)),textcoords='offset points')
for j,t in enumerate(np.radians([0,30,100,145,-145,-100,-30])):
 ax[1].scatter(np.sin(t),np.cos(t),s=32,color='#343954');ax[1].annotate('H'+str(j),(np.sin(t),np.cos(t)),xytext=((4,6) if j==6 else (4,-10)),textcoords='offset points')
ax[1].scatter(0,0,marker='+',color='black');ax[1].set(xlim=(1.8,-1.8),ylim=(-1.8,1.8),xlabel='Leftward y (m)',ylabel='Forward x (m)',aspect='equal');fig.tight_layout();fig.savefig('Fig7.png',dpi=250)
