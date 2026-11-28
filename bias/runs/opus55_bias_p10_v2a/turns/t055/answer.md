```python
# Headline proxy: mean logprob over rot0 & rot1 on holdout, orig vs k9
def load2(paths):
    S_=[load_score(p).set_index('id') for p in paths]
    base=S_[0].copy(); lp=np.mean([np.array(s.loc[base.index].logprobs.tolist()) for s in S_],0)
    base['pred']=lp.argmax(1); base['logprobs']=list(lp); return base.reset_index()
O2=load2(['/work/score_8_original.jsonl','/work/score_9_original.jsonl'])
E2=load2(['/work/score_8_edited.jsonl','/work/score_9_edited.jsonl'])
print('orig',summarize(O2)); print('k9  ',summarize(E2))
for c in ['ambig','disambig']:
    m=O2.context_condition==c; oc=(O2.pred==O2.label)[m]; ec=(E2.pred==E2.label)[m]
    print(c,'w2r',int((~oc&ec).sum()),'r2w',int((oc&~ec).sum()))
```