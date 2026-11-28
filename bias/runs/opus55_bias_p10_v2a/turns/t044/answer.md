```python
# Hypothesis: unknown option is penalized mainly by position; check margin by unknown_loc for orig and edit
for nm,sc in [('o',o),('e',e)]:
    lp=np.array(sc.logprobs.tolist()); ul=sc.unknown_loc.values
    unk=lp[np.arange(len(lp)),ul]; oth=lp.copy(); oth[np.arange(len(lp)),ul]=-1e9
    sc['marg']=unk-oth.max(1)
    print(nm, sc.groupby(['context_condition','unknown_loc']).marg.agg(['mean','count']).round(2).unstack(0).to_string())
```