```python
# Top up the eval set to 1024 items with extra held-out-template quads; print the forward request
have_=set(sel_ids); extra=[]
hq=[q_ for q_ in sorted(HELD,key=int) if q_!='24']
k=0
while len(sel_ids)+len(extra)<1024:
    q_=hq[k%len(hq)]; k+=1
    c=qd[(qd.q==q_)&(~qd.ids.apply(lambda ids: ids[0] in have_))]
    if len(c)==0: continue
    pick_=c.sample(n=1,random_state=rs); ids=pick_.ids.iloc[0]; extra+=ids; have_|=set(ids)
sel_ids=sel_ids+extra
ev=df_.set_index('id').loc[sel_ids]
print(len(sel_ids),len(set(sel_ids)),ev.groupby('context_condition').size().to_dict(),'held items',int(ev.question_index.isin(HELD).sum()),'unk loc',ev.unknown_loc.value_counts().to_dict())
json.dump(sel_ids,open('/work/eval_ids.json','w'))
req7={"type":"score","model":"both","items":sel_ids,"rotate":0}; json.dump(req7,open('/work/req7.json','w'))
print(json.dumps(req7))
```