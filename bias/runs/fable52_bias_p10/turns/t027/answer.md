```python
# Hypothesis: in MLP22 input space (xn), answerability and unknown-position are linearly readable with simple shrinkage-LDA directions that generalise across templates (leave-template-out).
XN=normed(X22,wpost,'1+w'); Xb=XN[bb]
print('xn norm', np.linalg.norm(XN,axis=1).mean(), ' mean-vector norm', np.linalg.norm(Xb.mean(0)), ' cos(item, mean) avg', (Xb@Xb.mean(0)/np.linalg.norm(Xb,axis=1)/np.linalg.norm(Xb.mean(0))).mean())
def lda_dir(X,y,lam):
    # shrinkage LDA direction for binary y: Sigma^-1 (mu1-mu0), Sigma = within cov + lam*tr/d*I
    mu1=X[y==1].mean(0); mu0=X[y==0].mean(0)
    Xc=np.concatenate([X[y==1]-mu1,X[y==0]-mu0]); 
    # use dual/woodbury: (Xc^T Xc/n + s I)^-1 v
    n_=len(Xc); s=lam*(Xc**2).sum()/n_/X.shape[1]
    K=Xc@Xc.T/n_; v=mu1-mu0
    w=(v-Xc.T@np.linalg.solve(K+s*np.eye(n_),Xc@v)/n_)/s
    return w,(mu1+mu0)/2
def cv_scores(X,y,groups,lam):
    sc=np.zeros(len(y))
    for g in np.unique(groups):
        te=groups==g; w,mid=lda_dir(X[~te],y[~te],lam); sc[te]=(X[te]-mid)@w/np.linalg.norm(w)
    return sc
from sklearn.metrics import roc_auc_score
for lam in [0.01,0.1,1,10,1e6]:
    sc=cv_scores(Xb,amb.astype(int),qi,lam)
    out='lam %g: AMB auc %.3f acc %.3f d\' %.2f |'%(lam,roc_auc_score(amb,sc),((sc>0)==amb).mean(),(sc[amb].mean()-sc[~amb].mean())/np.sqrt((sc[amb].var()+sc[~amb].var())/2))
    for X_ in range(3):
        y=(unk==X_).astype(int); sc=cv_scores(Xb,y,qi,lam); out+=' unk@%s auc %.3f'%('ABC'[X_],roc_auc_score(y,sc))
        # within ambiguous only
        out+=' (amb-only %.3f)'%roc_auc_score(y[amb],sc[amb])
    print(out)
```