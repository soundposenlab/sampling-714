"""Check archived layout counts and candidate choices without audio files."""
import numpy as np
from pathlib import Path
def read(f,skip=0):
    return np.loadtxt(f+'.csv',delimiter=',',skiprows=skip)
for root,k in [('',49),('validation/',56)]:
    x=read(root+'move',1)
    e=x[:,5:9]
    a=1+(np.degrees(np.arctan(np.tan(np.radians(e))+.2/x[:,9:13]))-e).argmax(1)
    assert len(x)==128 and (a!=x[:,29]).sum()==k
    assert read(root+'matched').shape==(128,5)
    assert read(root+'binaural',1).shape==(10240,7)
    assert read(root+'held',1).shape==(5120,7)
d=read('decision')
h=read('holdout')
assert d.shape==(256,10) and h.shape==(128,8)
np.testing.assert_allclose(d.sum(0)[[0,1,3,5,6,8]]*[6,18,3,6,18,3],[1076,1621,17,18,22,0])
np.testing.assert_equal(h.sum(0)[::2],[800,13,11,0])
print('Verified 256 primary layouts and 128 sensitivity layouts.')
