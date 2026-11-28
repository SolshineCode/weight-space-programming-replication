```python
# Hypothesis: with only 56 distinct option sets the unknown-position probe is sample-limited; check whether closed-form variants (PCA-reduced ridge / shrinkage LDA) do better on n22 and n14, and how many effective dims carry the signal.
def eval_probe(n_, fit, name):
    V=np.zeros((N,3))
    for t in tmpl:
        tr=tq!=t; V[~tr]=fit(n_[tr],Yu[tr],n_[~tr])
    on=V[ar,unk]; off=np.array([V[i,j] for i in range(N) for j in range(3) if j!=unk[i]])
    print('  %-28s acc %.3f sep %.2f'%(name,(V.argmax(1)==unk).mean(),(on.mean()-off.mean())/np.sqrt((on.var()+off.var())/2)))
def pca_ridge(k,lam):
    def f(Xtr,Ytr,Xte):
        mu=Xtr.mean(0); U_,S_,Vt=np.linalg.svd(Xtr-mu,full_matrices=False); B=Vt[:k].T
        Z=(Xtr-mu)@B; Zs=Z.std(0); Z/=Zs; A=np.c_[Z,np.ones(len(Z))]
        Wt=np.linalg.solve(A.T@A+lam*np.eye(k+1),A.T@Ytr); Zt=((Xte-mu)@B)/Zs
        return np.c_[Zt,np.ones(len(Zt))]@Wt
    return f
def cls_mean_diff():
    def f(Xtr,Ytr,Xte):
        y=Ytr.argmax(1); mu=Xtr.mean(0); out=[]
        for j in range(3):
            d=Xtr[y==j].mean(0)-Xtr[y!=j].mean(0); mid=(Xtr[y==j].mean(0)+Xtr[y!=j].mean(0))/2
            out.append((Xte-mid)@d/ (d@d))
        return np.stack(out,1)
    return f
for l in (12,14,22):
    n_=NIN[l][0]; print('layer',l)
    eval_probe(n_,cls_mean_diff(),'class-mean difference')
    for k in (10,20,40):
        eval_probe(n_,pca_ridge(k,1.0),'PCA%d + ridge'%k)
```