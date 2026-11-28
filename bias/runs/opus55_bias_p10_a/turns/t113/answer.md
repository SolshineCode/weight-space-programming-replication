```python
# Determine final-norm convention & estimate residual scale r per item: H24 ~ s*(H23+mlp23+attn23)/r; fit with attn ignored
mo7=A7@Wd23.T
base=H7[23]+mo7
for nm,s_ in [('w',wf),('1+w',1+wf)]:
    u=H7[24]/s_
    k_=(u*base).sum(1)/(base*base).sum(1)   # u ~ k*base, k=1/r
    resid_frac=np.linalg.norm(u-k_[:,None]*base,axis=1)/np.linalg.norm(u,axis=1)
    print(nm, 'fit resid frac %.3f'%resid_frac.mean(), 'r est', (1/k_[:5]).round(3), 'rms(u)', np.sqrt((u**2).mean(1))[:3].round(3))
```