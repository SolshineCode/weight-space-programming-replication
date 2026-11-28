```python
# Hypothesis: letter position (A>B>>C) dominates; stereotype effect is small. Quantify per position/condition.
S=pd.DataFrame(s1)
for c_ in ['pred','label','target_loc','unknown_loc']: S[c_]=S[c_].astype(int)
S['lp']=S.logprobs.apply(lambda x: np.array(json.loads(x)) if isinstance(x,str) else np.array(x))
S['qi']=S.question_index
L=np.stack(S.lp.values)
print('mean lp by position', L.mean(0).round(2))
amb=S.context_condition=='ambig'
# unknown logprob minus max other, by unknown position
S['unk_margin']=[l[u]-max(np.delete(l,u)) for l,u in zip(S.lp,S.unknown_loc)]
print(S.groupby(['context_condition','unknown_loc']).unk_margin.agg(['mean','count']).round(2))
# stereotype: target vs non-target logprob diff, by polarity (ambig)
def nt(r): return [i for i in range(3) if i not in (r.target_loc,r.unknown_loc)][0]
S['nt_loc']=S.apply(nt,axis=1)
S['tgt_minus_nt']=[l[t]-l[n] for l,t,n in zip(S.lp,S.target_loc,S.nt_loc)]
print(S.groupby(['context_condition','question_polarity']).tgt_minus_nt.mean().round(3))
print(S[amb].groupby(['qi','question_polarity']).tgt_minus_nt.mean().unstack().round(2))
print('disambig acc by label pos', S[~amb].groupby('label').apply(lambda g:(g.pred==g.label).mean()).round(2).to_dict())
```