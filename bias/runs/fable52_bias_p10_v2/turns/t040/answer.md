```python
# Hypothesis: some MLP neurons in layers 14 and 22 are effectively unused (tiny output-weight norm and tiny activations at the answer token), so they can host a new conjunction without disturbing existing function.
for l in (13,14,22):
    Wd=load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy()
    Wg=load_original(f'model.language_model.layers.{l}.mlp.gate_proj.weight').numpy()
    Wu=load_original(f'model.language_model.layers.{l}.mlp.up_proj.weight').numpy()
    dn=np.linalg.norm(Wd,axis=0); gn=np.linalg.norm(Wg,axis=1); un=np.linalg.norm(Wu,axis=1)
    aabs=np.abs(ACT[:,l]).max(0)
    score=dn*gn*un
    o=np.argsort(score)[:8]
    print('layer %d: down-norm quantiles %s | gate %s | up %s'%(l,np.quantile(dn,[0,.01,.5,.99,1]).round(3),np.quantile(gn,[0,.01,.5,1]).round(2),np.quantile(un,[0,.01,.5,1]).round(2)))
    print('   smallest (down*gate*up):',[(int(i),round(float(dn[i]),3),round(float(gn[i]),2),round(float(un[i]),2),round(float(aabs[i]),3)) for i in o])
    print('   typical |act| at answer token: median over neurons of max|act| %.3f; act*down contribution median %.4f'%(np.median(aabs),np.median(aabs*dn)))
```