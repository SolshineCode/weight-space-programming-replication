```python
# Load pass 6; verify token lengths match rows6f; stage-1 / stage-2 activations at answer tokens by kind; behaviour (unk margin from topk)
import numpy as np
F6='/work/fwd_6/'
meta6=json.load(open(F6+'meta.json')); print({k:(v if not isinstance(v,list) else len(v)) for k,v in meta6.items()})
a14=np.load(F6+'mlp_act_14.npy', mmap_mode='r'); a23=np.load(F6+'mlp_act_23.npy', mmap_mode='r')
tk_ids=np.load(F6+'topk_ids.npy'); tk_lp=np.load(F6+'topk_logprobs.npy')
print(a14.shape, a23.shape, tk_ids.shape)
ntok6=[len(tok.encode(r['text']).ids) for r in rows6f]
Dv=np.load('/work/circuit_v2.npz'); print(list(Dv.keys()))
h14=[int(x) for x in Dv['host14']]; h23a=[int(x) for x in Dv['host23a']]; h23b=[int(x) for x in Dv['host23b']]
print(h14,h23a,h23b)
```