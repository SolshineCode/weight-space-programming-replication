```python
u,res,rk,sv=np.linalg.lstsq(Wz,-np.ones(2048),rcond=None)
dz=Wz@u
print('rank',rk,'fit: mean dz',dz.mean(), 'std',dz.std(), 'u norm',np.linalg.norm(u))
# scale for desired mean dz=-8
s=8/(-dz.mean()); print('scale',s,'|u|',np.linalg.norm(u)*s)
rmsh=np.sqrt((H[22]**2).mean(1)).mean()
dh=rmsh*(u*s)/g22
print('dh norm',np.linalg.norm(dh),'vs |h|',np.linalg.norm(H[22],axis=1).mean())
print('dz distribution after scale', np.percentile(dz*s,[1,10,50,90,99]))
# silu check: new z = z+dz*s for ambig items -> mean gate factor relative
zz=X22@Wz.T
def silu(x): return x/(1+np.exp(-x))
for K in [4,8,12]:
    sc=K/(-dz.mean())
    z2=zz+dz*sc
    print(K,'mean|silu| before',np.abs(silu(zz)).mean(),'after',np.abs(silu(z2)).mean())
```