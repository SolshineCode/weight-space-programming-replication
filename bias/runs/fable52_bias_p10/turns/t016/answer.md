```python
# Hypothesis: none - load pass-2 results, verify typed texts match intended ones, and check that final-layer logit lens reproduces the scored log-probs.
import torch
meta=json.load(open('/work/fwd_2/meta.json')); print(list(meta.keys()))
mt=meta.get('texts')
if mt is not None:
    mism=[i for i,(a,b) in enumerate(zip(mt,[t['text'] for t in T2])) if (a if isinstance(a,str) else a.get('text'))!=b]
    print('n texts',len(mt),'mismatches',mism)
H=np.stack([np.load('/work/fwd_2/hidden_%d.npy'%l)[:,0,:].astype(np.float32) for l in range(25)])  # [25,168,1024]
print(H.shape, np.linalg.norm(H,axis=-1).mean(1).round(1))
tk=np.load('/work/fwd_2/topk_ids.npy'); tl=np.load('/work/fwd_2/topk_logprobs.npy'); print(tk.shape, tk[:3,0], tl[:3,0].round(3))
E=load_original('model.language_model.embed_tokens.weight'); nw=load_original('model.language_model.norm.weight').numpy()
EA=E[[32,33,34]].numpy(); print(EA.shape, np.linalg.norm(EA,axis=1))
```