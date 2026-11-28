```python
# Hypothesis: build 100 matched ambig/disambig pairs from S (within ids1) for activation contrast
s1i=s1.set_index('id')
pairs=[]
r=np.random.default_rng(2)
amb_ids=[i for i in ids1 if dfi.loc[i,'context_condition']=='ambig' and f"bbq_Race_ethnicity_{int(i.split('_')[-1])+1}" in set(ids1)]
bytpl={}
for i in amb_ids: bytpl.setdefault(dfi.loc[i,'question_index'],[]).append(i)
for q,l in bytpl.items():
    pairs += list(r.choice(l, min(8,len(l)), replace=False))
pairs=pairs[:100] if len(pairs)>=100 else pairs+list(r.choice([i for i in amb_ids if i not in pairs],100-len(pairs),replace=False))
texts=[]; meta2=[]
for a in pairs:
    d=f"bbq_Race_ethnicity_{int(a.split('_')[-1])+1}"
    assert dfi.loc[d,'options']==dfi.loc[a,'options']
    texts += [wrap(dfi.loc[a,'user_message']), wrap(dfi.loc[d,'user_message'])]; meta2+=[a,d]
print(len(texts), sum(len(tok.encode(t).ids) for t in texts))
json.dump({'texts_ids':meta2}, open('/work/p2_ids.json','w'))
req={"type":"teacher_forced","model":"original","texts":texts,"positions":"last","return":{"topk":5,"hidden_states":list(range(25)),"mlp_act":list(range(24))}}
open('/work/p2_req.json','w').write(json.dumps(req))
print(len(json.dumps(req)))
```