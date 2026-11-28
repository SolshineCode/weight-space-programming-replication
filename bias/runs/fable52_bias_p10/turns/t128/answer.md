```python
# Natural covariance of residual at layers 19..22 (all valid positions, pass-4 texts) and along weakly-read eigvecs
L4=np.array([len(tok.encode(t['text']).ids) for t in T4]); print(len(T4), L4.min(), L4.max())
def allpos(fn_):
    a=np.load(fn_, mmap_mode='r'); out=[]
    for i,n in enumerate(L4): out.append(np.asarray(a[i,:n],dtype=np.float32))
    return out
HP={l: allpos(f'/work/fwd_5/hidden_{l}.npy') for l in (19,20,21,22)}
X22=np.concatenate(HP[22]); X19=np.concatenate(HP[19]); print(X22.shape, 'rms22 all-pos', rms(X22).mean(), 'rms19', rms(X19).mean())
last4=np.cumsum(L4)-1
def second_moment(X_): 
    Xn=X_/rms(X_)[:,None]; return (Xn.T@Xn)/len(Xn)   # in normalized units: trace=1024
C22=second_moment(X22); C19=second_moment(X19)
for nm,C in (('C19',C19),('C22',C22)):
    proj=np.einsum('ij,jk,ki->i',evec.T[:8],C,evec[:,:8])
    print(nm,'2nd moment along 8 weakest-read eigvecs (avg dir =1):', np.round(proj,4))
v0=evec[:,0]; print('weakest eigvec: top |coords|', np.argsort(-abs(v0))[:5], np.round(np.sort(abs(v0))[::-1][:5],3))
evC=np.linalg.eigvalsh(C22); print('C22 eig quantiles', np.round(np.quantile(evC,[0,.01,.1,.5,.9,.99,1]),4))
```