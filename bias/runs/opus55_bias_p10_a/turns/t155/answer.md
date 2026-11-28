```python
# Hypothesis: per-position scale fit reproduces mlp_act23 at all positions -> exact MLP23 inputs XA (all tokens)
mo_all=None
var_idx=np.argsort(-np.abs(MA).mean(0))[:256]
Wg_s=Wg[var_idx]; Wu_s=Wu[var_idx]
grid=np.exp(np.linspace(np.log(0.05),np.log(60),60))
XA=[]; CA=[]; SA=[]
for i in range(123):
    L_=lens8[i]; n_=h24a[i,:L_].astype(np.float32)/(1+Wfin); m_=ma10[i,:L_].astype(np.float32); mo_=m_@Wd23o.T
    best=np.full(L_,np.inf); bs=np.zeros(L_)
    for sg in grid:
        mid_=sg*n_-mo_; xi=rms(mid_)*(1+pln); pr=silu(xi@Wg_s.T)*(xi@Wu_s.T)
        e=((pr-m_[:,var_idx])**2).sum(1); upd=e<best; best[upd]=e[upd]; bs[upd]=sg
    # refine
    for f in np.exp(np.linspace(-0.07,0.07,15)):
        sg=bs*f; mid_=sg[:,None]*n_-mo_; xi=rms(mid_)*(1+pln); pr=silu(xi@Wg_s.T)*(xi@Wu_s.T)
        e=((pr-m_[:,var_idx])**2).sum(1); upd=e<best; best[upd]=e[upd]; bs=np.where(upd,sg,bs)
    xi=rms(bs[:,None]*n_-mo_)*(1+pln); pr=silu(xi@Wg.T)*(xi@Wu.T)
    CA.append([np.corrcoef(pr[t],m_[t])[0,1] for t in range(L_)]); XA.append(xi); SA.append(bs)
cc_all=np.concatenate(CA); print('corr pct',np.round(np.percentile(cc_all,[0,1,5,50]),4))
```