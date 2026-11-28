```python
# Load pass-2 results; map tokens; find line-start decision positions and read P(Wait), P(</think>) there from top-50.
D2='/work/fwd_3/'
print(os.listdir(D2)[:8]); meta=json.load(open(D2+'meta.json')); print({k:(v if not isinstance(v,(list,dict)) else (type(v).__name__, len(v))) for k,v in meta.items()})
tlp=np.load(D2+'token_logprobs.npy'); tki=np.load(D2+'topk_ids.npy'); tkl=np.load(D2+'topk_logprobs.npy')
print(tlp.shape, tki.shape, tkl.shape)
```