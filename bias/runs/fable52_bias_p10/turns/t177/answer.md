```python
# How does s (stage-2 input along p_X) relate to stage-1 act in pass 8, and how big is natural p_X / dim-0 variation at all positions (pass-4 hidden_22, original)?
P=np.load('/work/v2_params.npz'); Pp=P['Pp']; print({k:P[k].shape for k in P.files})
print('s8 vs a1: slope fits per letter', [np.round(np.polyfit(a1[:,j],s8[:,j],1),3) for j in range(3)], 'corr',[np.corrcoef(a1[:,j],s8[:,j])[0,1].round(3) for j in range(3)])
print('s8 dis: q',q(s8[~amb8].ravel()),' max',s8[~amb8].max().round(2),' | amb at non-unk slots q',q(np.array([np.delete(s8[i],unk8[i]) for i in idx[amb8]]).ravel()))
m5=json.load(open('/work/fwd_5/meta.json')); L5=np.array(m5['lengths']); print(m5['files'] if 'files' in m5 else '', L5.max(), len(L5))
h22=np.load('/work/fwd_5/hidden_22.npy',mmap_mode='r'); print(h22.shape)
w23=load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy() if 'model.language_model.layers.23.post_attention_layernorm.weight' in NAMES else None
print([n for n in NAMES if 'layers.23.' in n and 'norm' in n])
```