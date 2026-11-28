```python
# Hypothesis: a 3-neuron conjunction in MLP22 [silu(beta*(ambiguity score)) * (unknown-at-X score)] writing letter X would raise ambiguous accuracy a lot at little disambiguated cost; predict with leave-template-out directions and logit arithmetic on the 148 pass-2 items.
def ridge_dir(X,y,lam):
    # ridge regression of y on centered X (dual form); returns w, x_mean, y_mean
    mu=X.mean(0); Xc=X-mu; n_=len(X); s=lam*(Xc**2).sum()/n_/X.shape[1]
    alpha=np.linalg.solve(Xc@Xc.T/n_+s*np.eye(n_),(y-y.mean()))/n_
    return Xc.T@alpha, mu, y.mean()
def design_scores(Xtr,amb_tr,unk_tr,Xte,lam_a=10,lam_u=10):
    wa,mua,ya=ridge_dir(Xtr,amb_tr.astype(float),lam_a)       # predicts P(amb)-like in [0,1]
    sa=(Xte-mua)@wa+ya
    T=[]
    for X_ in range(3):
        wu,muu,yu=ridge_dir(Xtr,(unk_tr==X_).astype(float),lam_u); T.append((Xte-muu)@wu+yu)
    return sa,np.stack(T,1)
SA=np.zeros(n); TU=np.zeros((n,3))
for g in np.unique(qi):
    te=qi==g; SA[te],TU[te]=design_scores(Xb[~te],amb[~te],unk[~te],Xb[te])
print('CV amb score: amb %.2f+-%.2f dis %.2f+-%.2f auc %.3f'%(SA[amb].mean(),SA[amb].std(),SA[~amb].mean(),SA[~amb].std(),roc_auc_score(amb,SA)))
print('CV unk scores: at unk letter %.2f+-%.2f, at other letters %.2f+-%.2f; argmax acc %.3f (amb only %.3f)'%(TU[ar,unk].mean(),TU[ar,unk].std(),(TU.sum(1)-TU[ar,unk]).mean()/2,np.delete(TU,[],1)[np.arange(n)[:,None]!=-1].std(),(TU.argmax(1)==unk).mean(),(TU.argmax(1)==unk)[amb].mean()))
Z0=LP2[bb]
def acc_of(Z): p=Z.argmax(1); return (p==lab)[amb].mean(),(p==lab)[~amb].mean(),np.bincount(p,minlength=3)
print('orig on these 148:',acc_of(Z0))
for th in [0.4,0.5,0.6]:
    for beta in [4,8]:
        for lamb in [2,4,8]:
            gate=silu(beta*(SA-th)); Z=Z0+lamb*gate[:,None]*(TU-0.33)
            a1,a2,lt=acc_of(Z); print('th %.1f beta %d gain %d: amb acc %.3f dis acc %.3f letters %s'%(th,beta,lamb,a1,a2,lt))
```