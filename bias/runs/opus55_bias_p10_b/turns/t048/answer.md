```python
# Hypothesis: keys (non-rotary dims 64:256) at the binding token after the UNKNOWN option differ consistently from those after person options -> a content key direction for 'unknown'
kn=load(L+'layers.23.self_attn.k_norm.weight').numpy(); qn=load(L+'layers.23.self_attn.q_norm.weight').numpy()
print(kn.shape,qn.shape)
lab64=[]; 
meta2_nums=json.load(open('/work/tf2_nums.json')); print(type(meta2_nums), len(meta2_nums), str(meta2_nums)[:200])
```