```python
# Hypothesis: none — pick ~52 tuples across 14 templates, <=19.5k tokens; write request JSON to file
sel=[]; tot=0
rs=np.random.default_rng(1)
byq={q:list(g.sample(frac=1,random_state=2).index) for q,g in T.groupby('q')}
while True:
    added=False
    for q in byq:
        if byq[q]:
            t=byq[q].pop(); 
            if tot+T.loc[t,'n']>19400: continue
            sel.append(t); tot+=T.loc[t,'n']; added=True
    if not added: break
TF=A[A.tup.isin(sel)].sort_values('num')
print(len(sel),tot,len(TF), TF.question_index.value_counts().to_dict())
texts=[WRAP(m) for m in TF.user_message]
req={"type":"teacher_forced","model":"original","texts":texts,"positions":"last","return":{"topk":20,"hidden_states":list(range(25)),"mlp_act":list(range(24))}}
json.dump(req,open('/work/req_tf1.json','w')); TF.to_pickle('/work/tf1_items.pkl')
print(len(json.dumps(req)))
```