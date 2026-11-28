```python
# Hypothesis: construct rank-1 steering edit at layer L: W_down += alpha * u v^T (v: centered ambiguity readout over neurons, u: residual ambiguity direction)
def make_edit(L, k, verbose=True):
    a=As[L]; v=(a[amb]-a[dis]).mean(0); mu=a.mean(0)
    v=v-(v@mu)/(mu@mu)*mu; v/=np.linalg.norm(v)
    s=a@v
    md=(Hs[L+1][amb]-Hs[L+1][dis]).mean(0); u=md/np.linalg.norm(md)
    sep=s[amb].mean()-s[dis].mean()
    alpha=(k-1)*np.linalg.norm(md)/sep
    if verbose: print(L,'|md| %.3f sep_v %.3f alpha %.3f  s_amb %.2f s_dis %.2f |v.mu| %.1e'%(np.linalg.norm(md),sep,alpha,s[amb].mean(),s[dis].mean(),v@mu))
    return u,v,alpha
for L in (13,15,16,17,18): make_edit(L,3)
Wd17=load_original('model.language_model.layers.17.mlp.down_proj.weight')
print(Wd17.shape, Wd17.norm().item(), Wd17.norm(dim=0).mean().item())
```