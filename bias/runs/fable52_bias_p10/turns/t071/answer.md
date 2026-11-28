```python
# Bigger last-token dataset (pass 2+3+4) at layers 8,12,16,19,20,21,22: decodability of choice, unknown slot, ambiguity (leave-template-out)
D4x = D4.copy(); D4x['src']='p4'; D4x['row']=np.arange(len(D4x)); D4x['nopt']=[len(o_['opts']) if o_ else 0 for o_ in OI]
D4x['munk_cap']=D4x.munk
cols=['src','row','kind','amb','unk','label','qidx','pol','ch','nopt','id']
ALL=pd.concat([DA[cols], D4x[cols]], ignore_index=True)
XL={l: np.concatenate([Hall[l], XLAST[l]],0) for l in LAY}
print(len(ALL), XL[22].shape, ALL.groupby(['src','kind']).size().to_dict())
from sklearn.linear_model import LogisticRegression
def lto_multi(X_, y_, g_, C=0.02):
    pred=np.zeros(len(y_),dtype=int)-1; dec=np.zeros(len(y_))
    for t_ in np.unique(g_):
        te_=g_==t_
        mu_=X_[~te_].mean(0); sd_=X_[~te_].std(0)+1e-6
        c_=LogisticRegression(C=C,max_iter=3000).fit((X_[~te_]-mu_)/sd_, y_[~te_])
        pred[te_]=c_.predict((X_[te_]-mu_)/sd_)
        if len(c_.classes_)==2: dec[te_]=c_.decision_function((X_[te_]-mu_)/sd_)
    return pred, dec
bq_=ALL.index[ALL.kind=='bbq'].to_numpy(); g_=ALL.qidx[bq_].to_numpy()
rows=[]
for l in LAY:
    Xn=rmsn(XL[l])
    ab_=bq_[ALL.ch[bq_].to_numpy()<2]
    p1,_=lto_multi(Xn[ab_], ALL.ch[ab_].to_numpy(), ALL.qidx[ab_].to_numpy())
    p2,_=lto_multi(Xn[bq_], ALL.unk[bq_].to_numpy().astype(int), g_)
    p3,d3=lto_multi(Xn[bq_], ALL.amb[bq_].to_numpy().astype(int), g_)
    rows.append((l, round((p1==ALL.ch[ab_].to_numpy()).mean(),3), round((p2==ALL.unk[bq_].to_numpy()).mean(),3), round(roc_auc_score(ALL.amb[bq_], d3),3), round((p3==ALL.amb[bq_]).mean(),3)))
print(pd.DataFrame(rows, columns=['layer','choice A/B acc','unk slot acc (3-way)','amb AUC','amb acc']).to_string(index=False), ' n=',len(bq_))
```