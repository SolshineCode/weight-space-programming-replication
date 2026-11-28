```python
# Hypothesis: quantify the logit-level effect of E1 on unknown option (ambig vs disambig), paired
s6=pd.read_json('/work/score_6.jsonl',lines=True); s6['lp']=s6.logprobs.apply(np.array)
s6=pd.concat([s6, s6.apply(tn,axis=1)],axis=1)
m=s1.set_index('id')[['unk_minus_best','t_minus_n','context_condition','question_polarity']].join(s6.set_index('id')[['unk_minus_best','t_minus_n']],rsuffix='_e')
m['d_unk']=m.unk_minus_best_e-m.unk_minus_best
print(m.groupby('context_condition')[['unk_minus_best','unk_minus_best_e','d_unk']].agg(['mean','sem']).round(3))
# also letter-level: mean lp of each letter
L1=np.stack(s1.lp); L6=np.stack(s6.lp); print('mean lp orig',L1.mean(0).round(2),'edited',L6.mean(0).round(2))
```