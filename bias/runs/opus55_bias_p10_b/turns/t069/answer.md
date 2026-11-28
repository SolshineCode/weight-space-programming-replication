```python
# same, fix rounding
for lam in [1e-3,1e-2,3e-2,1e-1,1.0]:
    sc_=np.zeros(64); nf=[]
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; ug=make_gate(tr_,lam); sc_[~tr_]=X18[~tr_]@ug
        nf.append(Xall[(~tr_)[tid]]@ug)
    nf=np.concatenate(nf)
    print(lam,'LOTO AUC',round(roc_auc_score(amb64,sc_),3),'final amb',sc_[amb64].mean().round(2),'dis',sc_[~amb64].mean().round(2),'sd',sc_.std().round(2),
          '| nonfinal heldout mean',nf.mean().round(2),'sd',nf.std().round(2),'frac>2',(np.abs(nf)>2).mean().round(3))
```