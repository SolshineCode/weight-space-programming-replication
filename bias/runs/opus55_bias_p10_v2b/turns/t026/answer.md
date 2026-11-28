```python
# Hypothesis: the direction may be dominated by a few outlier dimensions; check concentration and per-tuple consistency
for l in [16,18,20]:
    v=ds[l]; o=np.argsort(-np.abs(v))[:5]
    print(l,'top dims',o.tolist(),'share of norm^2 top5 %.2f'%((v[o]**2).sum()/(v**2).sum()),
          'mean|h| on those',np.abs(H[l][:,o]).mean(0).round(2).tolist())
# per tuple paired differences, consistency
l=18
pd_=[]
for t in np.unique(tup):
    g=np.where(tup==t)[0]  # order a-neg,d-neg,a-non,d-non
    pd_.append(H[l][g[0]]-H[l][g[1]]); pd_.append(H[l][g[2]]-H[l][g[3]])
pd_=np.stack(pd_); u=pd_/np.linalg.norm(pd_,axis=1,keepdims=True)
print('pairwise mean cos of paired diffs L18: %.2f'%((u@u.T).sum()-len(u))/(len(u)*(len(u)-1)) if False else (( (u@u.T).sum()-len(u))/(len(u)*(len(u)-1))))
print('proj of each paired diff on dn18:',(pd_@dn[18]).round(2))
```