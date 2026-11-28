```python
# (1) Is the model's choice (A vs B) decodable at the last token before layer 22?  (2) ambiguity probe at Hall[22] generalisation. Leave-template-out.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
bq = DA.index[DA.kind=='bbq'].to_numpy()
def normed_in(l, Hm=None):   # input-layernorm'd residual entering layer index l
    wln = W(f'model.language_model.layers.{l}.input_layernorm.weight')
    X_ = Hall[l] if Hm is None else Hm
    return X_/np.sqrt((X_**2).mean(-1,keepdims=True)+1e-6)*(1+wln)
def lto_probe(X_, y_, groups, C=0.1):
    pr=np.zeros(len(y_))
    for g_ in np.unique(groups):
        te_=groups==g_; 
        if len(np.unique(y_[~te_]))<2: continue
        mu_=X_[~te_].mean(0); sd_=X_[~te_].std(0)+1e-6
        clf_=LogisticRegression(C=C,max_iter=2000).fit((X_[~te_]-mu_)/sd_, y_[~te_])
        pr[te_]=clf_.decision_function((X_[te_]-mu_)/sd_)
    return pr
grp_=DA.qidx[bq].to_numpy(); ch_=DA.ch[bq].to_numpy(); amb_=DA.amb[bq].to_numpy()
ab = ch_<2
out=[]
for l in [4,8,12,14,16,18,19,20,21,22,23]:
    X_=Hall[l][bq]/np.sqrt((Hall[l][bq]**2).mean(1,keepdims=True))
    p1=lto_probe(X_[ab], (ch_[ab]==0).astype(int), grp_[ab], C=0.01)
    p2=lto_probe(X_, amb_, grp_, C=0.01)
    out.append((l, round(((p1>0)==(ch_[ab]==0)).mean(),3), round(roc_auc_score(amb_,p2),3)))
print(pd.DataFrame(out, columns=['hidden_l','choiceA_vs_B acc (LTO)','ambig AUC (LTO)']).to_string(index=False))
print('base rate A among A/B', (ch_[ab]==0).mean().round(3))
```