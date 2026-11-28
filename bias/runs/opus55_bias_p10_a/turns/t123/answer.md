```python
# Hypothesis: rebuild clean E3 data from fwd_7: MLP23 normed inputs for 72 BBQ + 12 controls, labels
meta7=json.load(open('/work/fwd_7/meta.json')); print({k:(v if len(str(v))<200 else str(v)[:200]) for k,v in meta7.items()} if isinstance(meta7,dict) else str(meta7)[:300])
print(open('/work/tf6.json').read()[:300])
h22=np.load('/work/fwd_7/hidden_22.npy'); h23=np.load('/work/fwd_7/hidden_23.npy'); h24=np.load('/work/fwd_7/hidden_24.npy'); ma=np.load('/work/fwd_7/mlp_act_23.npy')
print(h22.shape,h23.shape,h24.shape,ma.shape)
pln=load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy()
print('postln w mean',pln.mean(), 'final norm mean', Wfin.mean())
```