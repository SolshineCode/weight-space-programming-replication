```python
# Hypothesis (refined): after removing the letter-position and ambiguity effects, a content-level preference for the cannot-be-known option is still predictable from the last-token residual before layer 22.
grp_mean=pd.Series(m_unk).groupby([unk,amb]).transform('mean').values
y_res=m_unk-grp_mean
print('sd m_unk %.2f, sd residual %.2f; group means:'%(m_unk.std(),y_res.std()), pd.Series(m_unk).groupby([unk,amb]).mean().round(2).to_dict())
rows=[]
for l in [8,12,16,18,19,20,21,22,23]:
    r=dict(l=l)
    for lam in [1,10,100]:
        ph=cv_ridge(H[l][bb],y_res,qi,lam); r['r_lam%d'%lam]=round(np.corrcoef(ph,y_res)[0,1],2)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
```