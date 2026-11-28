```python
# Decompose amb/dis difference: is it the unknown option dropping or a person option rising? (per unknown position)
for u in range(3):
    for cond in [True,False]:
        s=(U1==u)&(A1==cond)
        oth=[j for j in range(3) if j!=u]
        lo=L[s][:,oth]
        print(u,'amb' if cond else 'dis', 'n',s.sum(),'lp_unk %.2f'%L[s,u].mean(), 'max_other %.2f'%lo.max(1).mean(), 'min_other %.2f'%lo.min(1).mean(), 'gap others %.2f'%np.abs(lo[:,0]-lo[:,1]).mean())
```