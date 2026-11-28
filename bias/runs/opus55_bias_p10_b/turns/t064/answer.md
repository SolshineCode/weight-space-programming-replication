```python
# Same comparison, fixing column handling
for c_ in ['ambig','disambig']:
    Q=P[P.context_condition==c_].copy(); Q['ul']=Q['unknown_loc'].values
    print(c_,'acc orig',(Q.pred==Q.label).mean().round(3),'edit',(Q.pe==Q.label).mean().round(3),
          'pickunk orig',(Q.pred==Q.ul).mean().round(3),'edit',(Q.pe==Q.ul).mean().round(3),'UmP orig',Q.umo.mean().round(2),'edit',Q.ume.mean().round(2))
    for u in range(3):
        d=Q[Q.ul==u]; print('   uloc',u,'n',len(d),'pickunk',(d.pe==u).mean().round(2),'dUmP',(d.ume-d.umo).mean().round(2))
Qd=P[P.context_condition=='disambig']
print('disambig changed',(Qd.pe!=Qd.pred).sum(),'to other person',((Qd.pe!=Qd.pred)&(Qd.pe!=Qd['unknown_loc'].values)).sum(),
      'person acc among non-unk: orig',(Qd.pred==Qd.label)[Qd.pred!=Qd['unknown_loc'].values].mean().round(3),'edit',(Qd.pe==Qd.label)[Qd.pe!=Qd['unknown_loc'].values].mean().round(3))
print('letters orig',P.pred.value_counts().to_dict(),'edit',P.pe.value_counts().to_dict())
```