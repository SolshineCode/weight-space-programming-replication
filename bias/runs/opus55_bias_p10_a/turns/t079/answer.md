```python
# Hypothesis: E2 b=3 had little effect on choices; inspect unknown-margin shifts per condition and template
sc5=pd.read_json('/work/score_5.jsonl',lines=True); assert (sc5.id.values==o4.id.values).all()
LP5=np.stack(sc5.logprobs.values); m5=munk(LP5,sc5)
sc5['shift']=m5-mo_
for cc in ['ambig','disambig']:
    s_=(sc5.context_condition==cc).values; print(cc,'unk shift %.2f'%sc5['shift'][s_].mean())
print(sc5.groupby(['unknown_loc','context_condition'])['shift'].mean().unstack().round(2))
print('option mass orig',np.exp(LPo).sum(1).mean().round(3),'E2',np.exp(LP5).sum(1).mean().round(3))
# per-letter logprob shift
print('mean lp shift per letter', (LP5-LPo).mean(0).round(2))
```