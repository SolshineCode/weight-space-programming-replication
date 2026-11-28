```python
H23=np.load('/work/fwd_5/hidden_23.npy').astype(np.float32)
texts5=json.load(open('/work/tf2.json'))['texts'][:20]
# the forward used 19 texts; match by order of my request (19 texts: tf2 first 20 minus the 20th?) check lengths
lens=[len(tok.encode(t).ids) for t in texts5]
print(lens)
tl5=np.load('/work/fwd_5/token_logprobs.npy'); print(tl5.shape, (tl5!=0).sum(1))
```