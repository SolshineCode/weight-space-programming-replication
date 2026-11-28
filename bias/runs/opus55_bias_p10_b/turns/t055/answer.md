```python
# Select ~100 ambig/disambig pairs from dev templates, stratified, total tokens <= 19,500
dv=df[df.question_index.isin(dev_t)].set_index('num')
pairs4=[]
cand=[n for n in dv.index if dv.loc[n,'context_condition']=='ambig' and (n+1) in dv.index and n not in meta2_nums and n+1 not in meta2_nums]
cd=pd.DataFrame({'n':cand,'qi':[dv.loc[n,'question_index'] for n in cand],'ul':[dv.loc[n,'unknown_loc'] for n in cand],'tot':[dv.loc[n,'ntok']+dv.loc[n+1,'ntok'] for n in cand]})
rng4=np.random.default_rng(4)
cd=cd.sample(frac=1,random_state=4).sort_values('tot',kind='stable')
sel4=[];tot=0;perq={}
for _,r_ in cd.sample(frac=1,random_state=5).iterrows():
    if perq.get(r_.qi,0)>=9 or r_.tot>200: continue
    if tot+r_.tot>19400: continue
    sel4.append(int(r_.n)); tot+=r_.tot; perq[r_.qi]=perq.get(r_.qi,0)+1
nums4=[x for n in sel4 for x in (n,n+1)]
print(len(sel4),tot,perq, pd.Series([dv.loc[n,'unknown_loc'] for n in sel4]).value_counts().to_dict())
texts4=[dv.loc[n,'text'] for n in nums4]
print(texts4[0][-80:].replace('\n','|'))
json.dump(nums4,open('/work/tf4_nums.json','w'))
req={"type":"teacher_forced","model":"original","texts":texts4,"positions":"all","return":{"topk":20,"hidden_states":[18]}}
json.dump(req,open('/work/req4.json','w')); len(json.dumps(req))
```