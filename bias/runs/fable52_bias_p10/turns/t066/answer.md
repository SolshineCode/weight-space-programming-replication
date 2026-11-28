```python
# Layer-22 linear attention weights: conv taps by block (q,k,v), head gate params
L22='model.language_model.layers.22.linear_attn.'
Wqkv=W(L22+'in_proj_qkv.weight'); conv22=W(L22+'conv1d.weight')[:,0,:]; Wout=W(L22+'out_proj.weight'); Wz=W(L22+'in_proj_z.weight')
Wa=W(L22+'in_proj_a.weight'); Wb=W(L22+'in_proj_b.weight'); Alog=W(L22+'A_log'); dtb=W(L22+'dt_bias'); nrm22=W(L22+'norm.weight')
for nm_,sl in (('q',slice(0,2048)),('k',slice(2048,4096)),('v',slice(4096,6144))):
    c_=conv22[sl]
    print(nm_, 'mean |tap|', np.abs(c_).mean(0).round(3), 'mean tap', c_.mean(0).round(3), 'share current-tap dominant', (np.abs(c_).argmax(1)==3).mean().round(2))
print('A_log', Alog.round(2)); print('dt_bias', dtb.round(2)); print('norm w', nrm22[:6].round(2), nrm22.mean().round(2))
print('in-ln weight stats', W('model.language_model.layers.22.input_layernorm.weight').mean().round(3))
```