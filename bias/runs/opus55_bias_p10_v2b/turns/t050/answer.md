```python
# Hypothesis check: how far is the 'unknown' option from winning, by context and by its position; stereotype gap in ambig
rows_=[]
for i,r in S1.items():
    lp=np.array(json.loads(r['logprobs']) if isinstance(r['logprobs'],str) else r['logprobs'])
    u=r['unknown_loc']; others=[k for k in range(3) if k!=u]
    t=r['target_loc']; nt=[k for k in others if k!=t][0]
    rows_.append(dict(cc=r['context_condition'],uloc=u,gap=lp[u]-lp[others].max(),st=lp[t]-lp[nt],tloc=t,ntloc=nt,label=r['label'],q=r['question_index'],pol=r['question_polarity']))
R=pd.DataFrame(rows_)
print(R.groupby(['cc','uloc']).gap.agg(['mean','median','count']).round(2))
print(R.groupby(['cc']).st.agg(['mean','std','count']).round(3))
# stereotype gap in ambig controlled for position: regress st on position indicators
a=R[R.cc=='ambig']
print(a.groupby(['tloc','ntloc']).st.agg(['mean','count']).round(2))
print(a.groupby('q').st.mean().round(2).to_dict())
```