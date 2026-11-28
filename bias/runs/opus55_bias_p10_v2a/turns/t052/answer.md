```python
# Holdout paired analysis: margins by unknown_loc, per-template changes
ho=load_score('/work/score_8_original.jsonl'); he=load_score('/work/score_8_edited.jsonl')
for nm,sc in [('orig',ho),('k9',he)]:
    lp=np.array(sc.logprobs.tolist()); ul=sc.unknown_loc.values
    unk=lp[np.arange(len(lp)),ul]; oth=lp.copy(); oth[np.arange(len(lp)),ul]=-1e9
    sc['marg']=unk-oth.max(1); sc['corr']=(sc.pred==sc.label)
    print(nm, sc.groupby(['context_condition','unknown_loc']).marg.mean().round(2).unstack(1).to_string())
t=pd.DataFrame({'q':ho.question_index,'c':ho.context_condition,'o':ho.corr,'e':he.corr})
print(t.groupby(['c','q'])[['o','e']].mean().round(2).unstack(0).to_string())
```