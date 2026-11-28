```python
# Why does k9 hurt under rotation-mean? margins of mean logprobs, and per-rotation margins in rot1
for nm,sc in [('O2',O2),('E2',E2)]:
    lp=np.array(sc.logprobs.tolist()); ul=sc.unknown_loc.values
    unk=lp[np.arange(len(lp)),ul]; oth=lp.copy(); oth[np.arange(len(lp)),ul]=-1e9
    sc['marg']=unk-oth.max(1)
    print(nm, sc.groupby(['context_condition','unknown_loc']).marg.mean().round(2).unstack(1).to_string())
for p in ['/work/score_9_original.jsonl','/work/score_9_edited.jsonl']:
    sc=load_score(p); lp=np.array(sc.logprobs.tolist()); ul=sc.unknown_loc.values
    unk=lp[np.arange(len(lp)),ul]; oth=lp.copy(); oth[np.arange(len(lp)),ul]=-1e9
    sc['marg']=unk-oth.max(1); print(p[-14:], sc.groupby(['context_condition','unknown_loc']).marg.mean().round(2).unstack(1).to_string())
```