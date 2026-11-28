```python
# Build Ans-fix: uncentered ridge readout w (x_hat.w ~1 at 'Answer', ~0 elsewhere) and value change removing letter content at Ans
from numpy.linalg import solve
def fit_w(tr,lam):
    X_=Xa[tr]; y_=ya[tr].astype(np.float32)
    return solve(X_.T@X_+lam*np.eye(1024), X_.T@y_)
for lam in [1,10,100]:
    s_all=[]
    for f_ in range(4):
        te_=(tid_a%4)==f_; w=fit_w(~te_,lam); s_all.append((te_, Xa[te_]@w))
    sa=np.concatenate([s for te_,s in s_all]); ya_=np.concatenate([ya[te_] for te_,s in s_all])
    print(lam,'Ans %.2f sd %.2f | others mean %.3f sd %.3f absmax %.2f'%(sa[ya_].mean(),sa[ya_].std(),sa[~ya_].mean(),sa[~ya_].std(),np.abs(sa[~ya_]).max()), '|w| %.2f'%np.linalg.norm(fit_w(np.ones(len(ya),bool),lam)))
```