```python
# Hypothesis: rmsn(hidden_19) is a usable proxy for the MLP18 input direction rmsn(mid18) (needed for non-last-position negatives)
m18=get_mid(18); x18=rmsn(m18); h19=rmsn(Hall[19])
cos=(x18*h19).sum(1)/np.linalg.norm(x18,axis=1)/np.linalg.norm(h19,axis=1)
print('cos mid18 vs hidden19 last tok: mean %.3f min %.3f'%(cos.mean(),cos.min()))
print('rms mid18 %.2f hidden19 %.2f hidden23 %.2f ; rms by layer:'%(np.sqrt((m18**2).mean()), np.sqrt((Hall[19]**2).mean()), np.sqrt((Hall[23]**2).mean())), [round(float(np.sqrt((Hall[l]**2).mean())),2) for l in range(12,24)])
mo=Hall[24]@0+ACTall[23]@W('model.language_model.layers.23.mlp.down_proj.weight').T
print('rms mlp23 out %.2f mlp22 out %.2f'%(np.sqrt((mo**2).mean()), np.sqrt(((ACTall[22]@W('model.language_model.layers.22.mlp.down_proj.weight').T)**2).mean())))
# centered similarity
xc=x18-x18.mean(0); hc=h19-h19.mean(0)
print('centered cos mean %.3f'%np.mean((xc*hc).sum(1)/np.linalg.norm(xc,axis=1)/np.linalg.norm(hc,axis=1)))
print(P4, type(meta4), list(meta4.keys())[:8] if isinstance(meta4,dict) else '', H19.shape, len4[:5] if hasattr(len4,'__len__') else len4, D4.shape if hasattr(D4,'shape') else type(D4), XL19.shape)
```