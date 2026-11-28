```python
d1['unk_rel']=[lp[i][d1.unknown_loc[i]]-np.logaddexp(*[lp[i][j] for j in range(3) if j!=d1.unknown_loc[i]]) for i in d1.index]
print(d1.groupby(['context_condition','unknown_loc']).unk_rel.agg(['mean','std','count']).round(2))
from sklearn.metrics import roc_auc_score
for u_ in range(3):
    s=d1[d1.unknown_loc==u_]; print(u_, 'AUC amb vs dis by unk_rel', roc_auc_score(s.context_condition=='ambig', s.unk_rel).round(3))
```