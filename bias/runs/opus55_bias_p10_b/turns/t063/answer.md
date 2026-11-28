```python
# Paired comparison of pass 4 (edit A, Delta=4) vs pass-1 original on the same 400 items
e4={json.loads(x)['id']:json.loads(x) for x in open('/work/score_4.jsonl')}
P=S[S.id.isin(e4)].copy()
P['pe']=[e4[i_]['pred'] for i_ in P.id]; LPe=np.array([e4[i_]['logprobs'] for i_ in P.id]); LPo=np.array(P.logprobs.tolist())
P['ume']=[ (e4[i_]['logprobs'][u]-np.mean([v for j,v in enumerate(e4[i_]['logprobs']) if j!=u])) for i_,u in zip(P.id,P.unknown_loc)]
P['umo']=[ (lp_[u]-np.mean([v for j,v in enumerate(lp_) if j!=u])) for lp_,u in zip(P.logprobs,P.unknown_loc)]
for c_ in ['ambig','disambig']:
    Q=P[P.context_condition==c_]
    print(c_,'acc orig',(Q.pred==Q.label).mean().round(3),'edit',(Q.pe==Q.label).mean().round(3),
          'pickunk orig',(Q.pred==Q.unknown_loc).mean().round(3),'edit',(Q.pe==Q.unknown_loc).mean().round(3),
          'UmP orig',Q.umo.mean().round(2),'edit',Q.ume.mean().round(2))
    print('   by unknown_loc pickunk edit',Q.groupby('unknown_loc').apply(lambda d:(d.pe==d.unknown_loc).mean()).round(2).to_dict(),
          ' dUmP',Q.groupby('unknown_loc').apply(lambda d:(d.ume-d.umo).mean()).round(2).to_dict())
Qd=P[P.context_condition=='disambig']
print('disambig: changed preds',(Qd.pe!=Qd.pred).sum(),' person->other person',((Qd.pe!=Qd.pred)&(Qd.pe!=Qd.unknown_loc)).sum())
```