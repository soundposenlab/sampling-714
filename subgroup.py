import numpy as np
x=np.loadtxt('move.csv',delimiter=',',skiprows=1);e=x[:,5:9];r=x[:,9:13];az=np.radians(x[:,1:5]);X=r*np.cos(az);Y=r*np.sin(az);Z=1.2+r*np.tan(np.radians(e));a=1+(np.degrees(np.arctan(np.tan(np.radians(e))+.2/r))-e).argmax(1);c=x[:,29].astype(int)
ok=(np.maximum(abs(X),abs(Y)).max(1)<1.65)&(Z.max(1)<=2.2)
for mask in [ok,ok&(a!=c)]:
 i=np.where(mask)[0];t=x[:,18:23];print(i,t[i,c[i]].mean(),t[i,a[i]].mean())
 for f in ['binaural','held']:
    b=np.loadtxt(f+'.csv',delimiter=',',skiprows=1)[:,4:].reshape(-1,128,5,2,3).mean(0)[:,:,1]
    d=b[i,c[i]]-b[i,a[i]];print(f,d.mean(0),(d<0).sum(0))
