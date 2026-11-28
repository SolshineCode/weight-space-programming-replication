```python
# Hypothesis: last-token residual encodes WHICH letter is the unknown option (needed to pick it); probe across layers with LOTO
from sklearn.linear_model import LogisticRegression
for lay in [10,14,16,18,19,20,21,22,23]:
    X_=H[:,lay].astype(np.float32); X_=X_/np.linalg.norm(X_,axis=1,keepdims=True)
    pr=np.zeros(64,int)
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; clf=LogisticRegression(C=10,max_iter=2000).fit(X_[tr_],ul64[tr_]); pr[~tr_]=clf.predict(X_[~tr_])
    ch64=LP64.argmax(1); pr2=np.zeros(64,int)
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; clf=LogisticRegression(C=10,max_iter=2000).fit(X_[tr_],ch64[tr_]) if len(set(ch64[tr_]))>1 else None; pr2[~tr_]=clf.predict(X_[~tr_])
    print(lay,'unknown_loc acc',(pr==ul64).mean().round(2),' chosen acc',(pr2==ch64).mean().round(2))
```