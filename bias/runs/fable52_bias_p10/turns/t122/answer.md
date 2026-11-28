```python
# Hypothesis: pre-norm rms of h24 is much larger than I assumed (S_fin overestimated ~16x). Infer s=rms(h24_pre) per item from consistency of recorded mlp_act_23 with mid23 = s*u - mlp23_out.
Hl=Hall
print('last-token rms by layer:', np.round([np.sqrt((Hl[l][:168]**2).mean(1)).mean() for l in range(25)],2))
u=Hl[24]/(1+fn)[None,:]
print('rms u', np.sqrt((u**2).mean(1))[:5])
D23=W('model.language_model.layers.23.mlp.down_proj.weight'); G23=W('model.language_model.layers.23.mlp.gate_proj.weight'); U23=W('model.language_model.layers.23.mlp.up_proj.weight'); pn23=W('model.language_model.layers.23.post_attention_layernorm.weight')
m23=ACTall[23]@D23.T
print('rms mlp23 out', np.sqrt((m23**2).mean(1))[:5], 'rms h23', np.sqrt((Hl[23]**2).mean(1))[:5])
def fit_s(i, grid=np.exp(np.linspace(np.log(0.3),np.log(300),60))):
    best=None
    for s in grid:
        mid=s*u[i]-m23[i]; x=rmsn(mid)*(1+pn23)
        a=silu_np(G23@x)*(U23@x)
        err=((a-ACTall[23][i])**2).sum()/ (ACTall[23][i]**2).sum()
        if best is None or err<best[1]: best=(s,err)
    return best
print([tuple(np.round(fit_s(i),3)) for i in [0,1,2,50,100,150]])
```