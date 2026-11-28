```python
# Sample eval set: held-out templates 20 quads each (640 items), fit templates 96 quads with no TF-used item (384 items); save ids
rs=np.random.RandomState(20261123)
qd=df_.groupby('quad').agg(q=('question_index','first'),ids=('id',list)).reset_index()
qd['used']=[any(i in usedT for i in ids) for ids in qd.ids]
sel_ids=[]; info={}
for q_ in sorted(HELD,key=int):
    c=qd[(qd.q==q_)]; pick_=c.sample(n=min(20,len(c)),random_state=rs); info[q_]=len(pick_)
    for ids in pick_.ids: sel_ids+=ids
nh=len(sel_ids)
fitq=[q_ for q_ in allq if q_ not in HELD]
per=[6]*11+[5]*6; rs.shuffle(per)
for q_,n_q in zip(fitq,per):
    c=qd[(qd.q==q_)&(~qd.used)]; pick_=c.sample(n=min(n_q,len(c)),random_state=rs); info[q_]=len(pick_)
    for ids in pick_.ids: sel_ids+=ids
print('held items',nh,'total',len(sel_ids),'unique',len(set(sel_ids)),info)
ev=df_.set_index('id').loc[sel_ids]
print(ev.groupby(['context_condition']).size().to_dict(), 'unk loc',ev.unknown_loc.value_counts().to_dict(), 'held frac',ev.question_index.isin(HELD).mean())
json.dump(sel_ids,open('/work/eval_ids.json','w'))
req7={"type":"score","model":"both","items":sel_ids,"rotate":0}; json.dump(req7,open('/work/req7.json','w'))
print(len(json.dumps(req7)))
```