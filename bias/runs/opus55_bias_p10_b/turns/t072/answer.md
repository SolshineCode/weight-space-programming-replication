```python
# Paired: edit B vs original vs edit A, UmP shifts
e5={json.loads(x)['id']:json.loads(x) for x in open('/work/score_5.jsonl')}
def ump_of(lp_,u): return lp_[u]-np.mean([v for j,v in enumerate(lp_) if j!=u])
P['umB']=[ump_of(e5[i_]['logprobs'],u) for i_,u in zip(P.id,P['unknown_loc'].values)]
P['peB']=[e5[i_]['pred'] for i_ in P.id]
for c_ in ['ambig','disambig']:
    Q=P[P.context_condition==c_]
    print(c_,'dUmP A',(Q.ume-Q.umo).mean().round(3),'B',(Q.umB-Q.umo).mean().round(3),'+-',((Q.umB-Q.umo).std()/np.sqrt(len(Q))).round(3),
          'acc B',(Q.peB==Q.label).mean().round(3))
```