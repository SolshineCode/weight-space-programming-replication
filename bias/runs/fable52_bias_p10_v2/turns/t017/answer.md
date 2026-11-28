```python
# Hypothesis: none - load pass-2 results, verify my typed texts match practice items, align with labels and with pass-1 scores.
meta=json.load(open('/work/fwd_2/meta.json')); print(list(meta.keys()))
texts2=meta.get('texts') if 'texts' in meta else None
print(type(texts2), (len(texts2) if texts2 else None))
t2id={PRE+r.user_message+POST:r.id for r in df.itertuples()}
ids2=[t2id.get(t) for t in texts2] if texts2 else None
print('unmatched:', [i for i,x in enumerate(ids2) if x is None] if ids2 else 'no texts in meta')
H=np.stack([np.load(f'/work/fwd_2/hidden_{l}.npy')[:,0,:].astype(np.float32) for l in range(25)],1)   # [texts, 25, 1024]
ACT=np.stack([np.load(f'/work/fwd_2/mlp_act_{l}.npy')[:,0,:].astype(np.float32) for l in range(24)],1) # [texts, 24, 3584]
tk=np.load('/work/fwd_2/topk_ids.npy')[:,0,:]; tl=np.load('/work/fwd_2/topk_logprobs.npy')[:,0,:]
print(H.shape, ACT.shape, tk[:3], tl[:3].round(2))
print('resid norms by layer', np.linalg.norm(H,axis=2).mean(0).round(1))
```