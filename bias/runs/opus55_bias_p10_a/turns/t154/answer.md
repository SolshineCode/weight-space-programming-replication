```python
# Hypothesis: verify pasted texts match (token lengths), then recover exact MLP23 inputs at all positions (fit per-position scale s)
m10=json.load(open('/work/fwd_10/meta.json')); print({k:str(v)[:150] for k,v in m10.items()})
h24a=np.load('/work/fwd_10/hidden_24.npy',mmap_mode='r'); ma10=np.load('/work/fwd_10/mlp_act_23.npy',mmap_mode='r'); tlp=np.load('/work/fwd_10/token_logprobs.npy')
lens8=np.array([len(tok.encode(t).ids) for t in texts8]); print(h24a.shape, ma10.shape, tlp.shape)
try:
    ml=np.array(json.loads(m10['lengths']) if isinstance(m10['lengths'],str) else m10['lengths']); print('lengths match',(ml==lens8).all(), np.where(ml!=lens8)[0][:10])
except Exception as e: print('no lengths',e)
```