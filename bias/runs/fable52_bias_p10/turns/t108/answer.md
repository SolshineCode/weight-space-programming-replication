```python
# Choose 3 near-dead MLP18 neurons to repurpose: smallest contribution norm |act|*|down col| over all pass-5 positions and pass-2/3 last tokens
dn=np.linalg.norm(D18,axis=0)
mx=np.zeros(3584); sm=np.zeros(3584); n=0
for i in range(len(len6)):
    a=np.abs(np.asarray(A18[i,:int(len6[i])],dtype=np.float32)); mx=np.maximum(mx,a.max(0)); sm+=a.sum(0); n+=a.shape[0]
mxl=np.abs(ACTall[18]).max(0); 
imp_max=np.maximum(mx,mxl)*dn; imp_mean=sm/n*dn
order=np.argsort(imp_max)
print('lowest max-contrib neurons:', order[:8], imp_max[order[:8]].round(4), 'mean contrib', imp_mean[order[:8]].round(5))
print('median max-contrib %.3f, median mean-contrib %.4f; typical MLP18 out norm 2.66'%(np.median(imp_max), np.median(imp_mean)))
G18=W('model.language_model.layers.18.mlp.gate_proj.weight'); U18=W('model.language_model.layers.18.mlp.up_proj.weight')
print('row norms of chosen: gate', np.linalg.norm(G18[order[:8]],axis=1).round(2), 'up', np.linalg.norm(U18[order[:8]],axis=1).round(2), 'down', dn[order[:8]].round(3), '| medians', np.median(np.linalg.norm(G18,axis=1)).round(2), np.median(np.linalg.norm(U18,axis=1)).round(2), np.median(dn).round(3))
pn18=W('model.language_model.layers.18.post_attention_layernorm.weight'); print('1+w_pn18: min %.3f max %.3f'%((1+pn18).min(), (1+pn18).max()))
```