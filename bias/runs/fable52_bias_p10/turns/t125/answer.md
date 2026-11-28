```python
# Hypothesis: residual norm grows late; estimate pre-final-norm scale c and mid23 (MLP23 input) at last token
rms=lambda X_: np.sqrt((X_**2).mean(-1))
print('rms hidden by layer (last tok, mean over texts):', np.round([rms(Hall[l]).mean() for l in range(25)],2))
D23=W('model.language_model.layers.23.mlp.down_proj.weight')
m23=ACTall[23]@D23.T
u24=Hall[24]/(1+fn)[None,:]
# LS estimate of c: c*u = hidden_23 + attn23 + m23
c_ls=((u24*(Hall[23]+m23)).sum(1))/((u24**2).sum(1))
print('c_ls quantiles', np.round(np.quantile(c_ls,[0,.1,.5,.9,1]),3), 'rms(1+fn)', rms(1+fn), 'fn range', (1+fn).min(), (1+fn).max())
attn23=c_ls[:,None]*u24-Hall[23]-m23
print('rms hidden23', rms(Hall[23]).mean(), 'rms m23', rms(m23).mean(), 'rms attn23 est', rms(attn23).mean(), 'rms pre', rms(c_ls[:,None]*u24).mean())
# consistency check of scale via MLP23 acts: compare predicted act from mid23 estimate vs observed for a few c scalings
G23=W('model.language_model.layers.23.mlp.gate_proj.weight'); U23=W('model.language_model.layers.23.mlp.up_proj.weight'); w23=W('model.language_model.layers.23.post_attention_layernorm.weight')
idx=np.arange(0,296,10)
for sc in [0.8,0.9,1.0,1.1,1.25,1.5]:
    mid=sc*c_ls[idx,None]*u24[idx]-m23[idx]
    x=rmsn(mid)*(1+w23)
    pa=silu_np(x@G23.T)*(x@U23.T)
    print(sc, 'act match rel err', np.linalg.norm(pa-ACTall[23][idx])/np.linalg.norm(ACTall[23][idx]))
```