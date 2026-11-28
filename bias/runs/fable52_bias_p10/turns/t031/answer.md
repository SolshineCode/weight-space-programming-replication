```python
# Hypothesis: the conjunction design is better supported at layers 12-18 (cleaner unknown-position readout) than at 22; compare CV amb AUC and unknown-position argmax accuracy across MLP-input layers, with a few ridge strengths.
def acc_of(Z): p=Z.argmax(1); return (p==lab)[amb].mean(),(p==lab)[~amb].mean(),np.bincount(p,minlength=3)
def cv_design(Xl,lam_a=10,lam_u=10):
    SA=np.zeros(n); TU=np.zeros((n,3))
    for g in np.unique(qi):
        te=qi==g; SA[te],TU[te]=design_scores(Xl[~te],amb[~te],unk[~te],Xl[te],lam_a,lam_u)
    return SA,TU
rows=[]
MID={l:midnorm(l) for l in range(8,23)}
for l in range(8,23):
    r=dict(l=l)
    for lam_u in [1,10]:
        SA_,TU_=cv_design(MID[l][bb],10,lam_u)
        r['ambAUC']=round(roc_auc_score(amb,SA_),3); r['unk_acc_lam%d'%lam_u]=round((TU_.argmax(1)==unk).mean(),3); r['unk_acc_amb_lam%d'%lam_u]=round((TU_.argmax(1)==unk)[amb].mean(),3)
        r['gap_lam%d'%lam_u]=round((TU_[ar,unk].mean()-TU_[msk].mean())/TU_[msk].std(),2)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
```