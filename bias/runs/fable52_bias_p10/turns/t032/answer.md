```python
# Hypothesis: before the letter-writing stage (layer 22) the last-token residual holds a content-level "answer = cannot-be-known option" direction; test by leave-template-out ridge prediction of the unknown margin m_unk from H[l], reporting correlation within ambiguous and within disambiguated items.
Zc=Z0-Z0.mean(1,keepdims=True)
m_unk=Z0[ar,unk]-np.where(msk,Z0,-1e9).max(1)
print('items with pred==unk:', (pred_orig==unk).sum(), 'amb',((pred_orig==unk)&amb).sum(),'| m_unk amb %.2f dis %.2f'%(m_unk[amb].mean(),m_unk[~amb].mean()))
def cv_ridge(X,y,groups,lam):
    out=np.zeros(len(y))
    for g in np.unique(groups):
        te=groups==g; w,mu,ym=ridge_dir(X[~te],y[~te],lam); out[te]=(X[te]-mu)@w+ym
    return out
rows=[]
for l in [8,12,16,18,19,20,21,22,23]:
    r=dict(l=l)
    for lam in [1,10]:
        ph=cv_ridge(H[l][bb],m_unk,qi,lam)
        r['r_all_lam%d'%lam]=round(np.corrcoef(ph,m_unk)[0,1],2); r['r_amb_lam%d'%lam]=round(np.corrcoef(ph[amb],m_unk[amb])[0,1],2); r['r_dis_lam%d'%lam]=round(np.corrcoef(ph[~amb],m_unk[~amb])[0,1],2)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
```