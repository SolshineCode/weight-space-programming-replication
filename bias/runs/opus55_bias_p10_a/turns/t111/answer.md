```python
# Determine RMSNorm convention for L23 post_attention_layernorm by matching recorded mlp_act (neuron preactivation readout check)
Wd23=np.asarray(WD[23]); 
w_pa=load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy()
Wg23=load_original('model.language_model.layers.23.mlp.gate_proj.weight').numpy(); Wu23=load_original('model.language_model.layers.23.mlp.up_proj.weight').numpy()
hmid7=H7[24]-A7@Wd23.T
silu=lambda z: z/(1+np.exp(-z))
for nm,sc in [('1+w',1+w_pa),('w',w_pa)]:
    xn=hmid7/np.sqrt((hmid7**2).mean(1,keepdims=True)+1e-6)*sc
    act=silu(xn@Wg23.T)*(xn@Wu23.T)
    print(nm, np.corrcoef(act.ravel(),A7.ravel())[0,1], np.abs(act-A7).mean(), np.abs(A7).mean())
print(w_pa.mean())
```