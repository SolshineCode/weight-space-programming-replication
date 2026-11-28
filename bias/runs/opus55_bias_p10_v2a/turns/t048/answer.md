```python
# Compare k=9 (pass 7) with orig and k=4 on the same 400 items: accuracy, margins by unknown_loc, option mass
k9=load_score('/work/score_7.jsonl')
oo=o.set_index('id').loc[k9.id].reset_index(); ee=e.set_index('id').loc[k9.id].reset_index()
for nm,sc in [('orig',oo),('k4',ee),('k9',k9)]:
    lp=np.array(sc.logprobs.tolist()); ul=sc.unknown_loc.values
    unk=lp[np.arange(len(lp)),ul]; oth=lp.copy(); oth[np.arange(len(lp)),ul]=-1e9
    sc['marg']=unk-oth.max(1)
    print(nm, summarize(sc), 'mass %.3f'%sc.option_mass.mean())
    print(sc.groupby(['context_condition','unknown_loc']).marg.mean().round(2).unstack(1).to_string())
```