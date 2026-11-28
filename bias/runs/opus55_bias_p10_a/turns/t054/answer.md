```python
# Hypothesis: verify the MLP/attn split at layer 23 by recomputing MLP output from mlp_act and down_proj
Wd23=load('model.language_model.layers.23.mlp.down_proj.weight').numpy()
mo=M[23].astype(np.float32)@Wd23.T
print(np.abs(mo-mlp_out[23]).max(), np.linalg.norm(mo,axis=1).mean(), np.linalg.norm(Hf[24]-Hf[23],axis=1).mean())
cm=(mo*D_).sum(-1); ca=((Hf[24]-Hf[23]-mo)*D_).sum(-1)
print('mlp amb %.2f dis %.2f | attn amb %.2f dis %.2f'%(cm[isA].mean(),cm[~isA].mean(),ca[isA].mean(),ca[~isA].mean()))
```