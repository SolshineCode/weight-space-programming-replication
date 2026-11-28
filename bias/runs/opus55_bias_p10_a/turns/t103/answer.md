```python
# Shrink pass-6 set to keep the request manageable: 72 BBQ (3 amb+3 dis per dev template, random perms) + 12 controls
cnt={}; keep=[]
for i,m in enumerate(meta6):
    k_=(m['q'],m['cond'])
    if cnt.get(k_,0)<3: cnt[k_]=cnt.get(k_,0)+1; keep.append(i)
ctrl_keep=[0,2,10,12,14,16]+[20,21,24,25]+[30,31]
T6=[texts6[i] for i in keep]+[ctrl[j]['text'] for j in ctrl_keep]
M6=[meta6[i] for i in keep]; C6=[ctrl[j] for j in ctrl_keep]
print(len(T6), np.bincount([m['ul'] for m in M6]), sum(len(tok.encode(t).ids) for t in T6))
req=json.dumps({"type":"teacher_forced","model":"original","texts":T6,"positions":"last","return":{"hidden_states":[22,23,24],"mlp_act":[23]}})
json.dump(dict(M6=M6,C6=[{k:v for k,v in c.items() if k!='text'} for c in C6]),open('/work/tf6.json','w'))
open('/work/req6.json','w').write(req); print(len(req))
```