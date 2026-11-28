```python
# Rebuild a smaller pass-8 request (~120 texts) to keep the request transcribable; same design
rng8=np.random.default_rng(89)
rows8=[]
for t in TF_HELD:
    for i_ in pick(t,'disambig',7): rows8.append(dict(kind='D',id=i_,rot=0))
    for i_ in pick(t,'ambig',4): rows8.append(dict(kind='A',id=i_,rot=0))
for t in FIT_T:
    for i_ in pick(t,'disambig',1): rows8.append(dict(kind='D',id=i_,rot=0))
    for i_ in pick(t,'ambig',1): rows8.append(dict(kind='A',id=i_,rot=0))
base=list(rows8); rsel=rng8.choice(len(base),12,replace=False)
for j_,k in enumerate(rsel): rows8.append(dict(kind=base[k]['kind'],id=base[k]['id'],rot=1+(j_%2)))
for r in rows8:
    it=prac[r['id']]; r['text']=wrap(um_from(it,r['rot'])); r['tmpl']=it['question_index']
    r['unk']=(it['unknown_loc']-r['rot'])%3; r['label']=(it['label']-r['rot'])%3
ex_small=[x for x in extra8 if x['kind']=='K4'][:12]+[x for x in extra8 if x['kind']=='K3'][:4]+[x for x in extra8 if x['kind']=='KU']+[x for x in extra8 if x['kind'] in('OA','OD')][:12]
rows8f=rows8+ex_small
ntok8=[len(tok.encode(r['text']).ids) for r in rows8f]
req8={"type":"teacher_forced","model":"edited","texts":[r['text'] for r in rows8f],"positions":"last","return":{"token_logprobs":True,"topk":20,"hidden_states":[14,15,22,23,24],"mlp_act":[14,23]}}
json.dump(rows8f,open('/work/pass8_rows.json','w')); json.dump(req8,open('/work/req8.json','w'))
s8=json.dumps(req8,ensure_ascii=True)
print(len(rows8f),sum(ntok8),len(s8),Counter((r['kind'],r['rot']) for r in rows8f))
gm=[(G7i.loc[r['id']].gp>1) for r in rows8 if r['rot']==0]; print('misfire share among selected rot0:',np.mean(gm))
```