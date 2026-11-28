```python
# 2-rotation mean on holdout: orig vs k4 vs k9
K4=load2(['/work/score_10.jsonl','/work/score_11.jsonl'])
print('orig',summarize(O2)); print('k4  ',summarize(K4)); print('k9  ',summarize(E2))
for c in ['ambig','disambig']:
    m=O2.context_condition==c; oc=(O2.pred==O2.label)[m]; ec=(K4.set_index('id').loc[O2.id].pred.values==O2.label.values)[m.values]
    print(c,'k4 w2r',int((~oc.values&ec).sum()),'r2w',int((oc.values&~ec).sum()))
```