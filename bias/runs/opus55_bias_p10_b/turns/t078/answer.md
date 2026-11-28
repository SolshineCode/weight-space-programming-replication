```python
# Paired analysis of edit C vs original: UmP shifts by condition and unknown position
e6={json.loads(x)['id']:json.loads(x) for x in open('/work/score_6.jsonl')}
P['umC']=[ump_of(e6[i_]['logprobs'],u) for i_,u in zip(P.id,P['unknown_loc'].values)]
P['peC']=[e6[i_]['pred'] for i_ in P.id]
for c_ in ['ambig','disambig']:
    Q=P[P.context_condition==c_]; ulq=Q['unknown_loc'].values
    print(c_,'dUmP C',(Q.umC-Q.umo).mean().round(3),'+-',((Q.umC-Q.umo).std()/np.sqrt(len(Q))).round(3),'by uloc',[ (Q.umC-Q.umo)[ulq==u].mean().round(2) for u in range(3)],
          'changed preds',(Q.peC!=Q.pred).sum())
LPC=np.array([e6[i_]['logprobs'] for i_ in P.id])
print('mean letter logprob change (A,B,C):',(LPC-LPo).mean(0).round(3))
```