```python
# Hypothesis: in disambiguated items the model already separates the two persons (|L_k - L_l| large), in ambiguous ones not.
pm=np.array([abs(lgD[i,[j for j in range(3) if j!=ulD[i]][0]]-lgD[i,[j for j in range(3) if j!=ulD[i]][1]]) for i in range(144)])
print('|person margin| amb',pm[A].mean().round(3),np.median(pm[A]).round(3),' dis',pm[~A].mean().round(3),np.median(pm[~A]).round(3))
# held-out pass 8 original logprobs
lo=np.array(O8.logprobs.tolist()); ul=O8.unknown_loc.values; Am=(O8.context_condition=='ambig').values
pm8=np.array([abs(np.diff(np.delete(lo[i],ul[i]))[0]) for i in range(len(lo))])
print('held-out amb',pm8[Am].mean().round(3),' dis',pm8[~Am].mean().round(3))
from sklearn.metrics import roc_auc_score
print('AUC dis vs amb: dev',roc_auc_score(~A,pm).round(3),' held',roc_auc_score(~Am,pm8).round(3))
# among held-out dis r->w items, their margins
print('r->w dis margins', np.sort(pm8[O8.set_index('id').index.isin(od[r2w_].index)]).round(2))
```