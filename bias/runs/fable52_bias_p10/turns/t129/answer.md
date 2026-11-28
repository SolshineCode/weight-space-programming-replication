```python
# Choose private directions: low natural variance (layers 19-22 all pos + last-token mid23) AND weakly read by layers 19-23/unembed
X20=np.concatenate(HP[20]); X21=np.concatenate(HP[21])
# refine pre-final scale per text by 1-D match on MLP23 acts, to get mid23 at last token (296 texts)
scs=np.linspace(0.95,1.3,36); best=np.zeros(296)
for i0 in range(0,296,37):
    sl=slice(i0,i0+37); errs=[]
    for sc in scs:
        mid=sc*c_ls[sl,None]*u24[sl]-m23[sl]; x=rmsn(mid)*(1+w23)
        pa=silu_np(x@G23.T)*(x@U23.T); errs.append(((pa-ACTall[23][sl])**2).sum(1))
    best[sl]=scs[np.argmin(np.array(errs),0)]
print('scale quantiles', np.quantile(best,[0,.1,.5,.9,1]))
cfin=best*c_ls; pre_fin=cfin[:,None]*u24; mid23=pre_fin-m23
print('rms pre_fin', rms(pre_fin).mean(), 'rms mid23', rms(mid23).mean(), rms(mid23).std())
np.save('/work/mid23_last.npy', mid23.astype(np.float32)); np.save('/work/cfin_last.npy', cfin)
Cs=[second_moment(X_) for X_ in (X19,X20,X21,X22)]+[second_moment(Hall[l]) for l in (19,20,21,22,23)]+[second_moment(mid23), second_moment(pre_fin)]
Cnat=sum(Cs)/len(Cs)
evn,evecn=np.linalg.eigh(Cnat)
print('Cnat eig quantiles', np.round(np.quantile(evn,[0,.01,.05,.1,.2,.5]),4))
for k in (30,60,100,200):
    B=evecn[:,:k]; Mk=B.T@Mread@B; e2,v2=np.linalg.eigh(Mk)
    P=B@v2[:,:3]
    print(k,'read eig lowest', np.round(e2[:4],3), 'var of chosen 3:', np.round(np.einsum('ji,jk,ki->i',P,Cnat,P),4), 'max over layers', np.round(max(np.einsum('ji,jk,ki->i',P,C,P).max() for C in Cs),4))
```