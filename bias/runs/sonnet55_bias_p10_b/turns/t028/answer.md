```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
for l in [4,8,12,14,16,18,20,21,22,23,24]:
    X=H[l]
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=500))
    a=cross_val_score(clf,X,amb.astype(int),cv=6).mean()
    u=cross_val_score(clf,X,unk,cv=6).mean()
    p=cross_val_score(clf,X,lab,cv=6).mean()
    print(l,'amb',round(a,2),'unkpos',round(u,2),'label',round(p,2))
```