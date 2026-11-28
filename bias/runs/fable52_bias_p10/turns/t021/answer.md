```python
# Hypothesis: before layer 22 the last token already encodes (non-letter-aligned) which option will be chosen and whether the context is ambiguous; test with leave-template-out linear probes per layer.
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold
qi=m.question_index.values; gi=M2[b].gi.values
pred_orig=LP2[bb].argmax(1)
def cvacc(X,y,groups,C=0.5):
    accs=[]; 
    for tr,te in GroupKFold(n_splits=6).split(X,y,groups):
        mu=X[tr].mean(0); sd=X[tr].std(0)+1e-6
        clf=LogisticRegression(C=C,max_iter=300).fit((X[tr]-mu)/sd,y[tr]); accs.append((clf.predict((X[te]-mu)/sd)==y[te]).mean())
    return np.mean(accs)
rows=[]
for l in [0,4,8,12,14,16,18,20,21,22,23,24]:
    X=H[l][bb]
    rows.append(dict(l=l, amb=cvacc(X,amb.astype(int),qi), unk_loc=cvacc(X,unk,qi), label_dis=cvacc(X[~amb],lab[~amb],qi[~amb]), pred=cvacc(X,pred_orig,qi)))
print(pd.DataFrame(rows).round(2).to_string())
print('base rates: unk', np.bincount(unk)/n, 'label_dis', np.bincount(lab[~amb])/(~amb).sum(), 'pred', np.bincount(pred_orig)/n)
```