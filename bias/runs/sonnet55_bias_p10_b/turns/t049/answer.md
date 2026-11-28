```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
sk=StratifiedKFold(5,shuffle=True,random_state=0)
for l in range(6,25,2):
    Xl=Hl[l]; Xl=(Xl-Xl.mean(0))/ (Xl.std(0)+1e-3)
    s_all=cross_val_score(LogisticRegression(C=0.01,max_iter=2000),Xl,lab,cv=sk).mean()
    s_amb=cross_val_score(LogisticRegression(C=0.01,max_iter=2000),Xl[am],lab[am],cv=StratifiedKFold(4,shuffle=True,random_state=0)).mean()
    s_amb2=cross_val_score(LogisticRegression(C=0.01,max_iter=2000),Xl,am,cv=sk).mean()
    print(l, round(s_all,2), round(s_amb,2), 'amb-vs-dis',round(s_amb2,2))
```