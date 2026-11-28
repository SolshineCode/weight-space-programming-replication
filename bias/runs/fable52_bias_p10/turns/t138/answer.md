```python
# Finalize private directions on all data; in-sample prediction with thresholded-quadratic stage 2
Cfull=(cov_of(Xs)+cov_of([Y19n]))/2 + cov_of([x23n]) + 0.2*Wr + 0.05*Mread
e_,v_=np.linalg.eigh(Cfull); Pp=v_[:,:3].copy()
for j in range(3): Pp[:,j]/=np.linalg.norm(Pp[:,j])
print('read', np.diag(Pp.T@Mread@Pp).round(2), 'writer', np.diag(Pp.T@Wr@Pp).round(2), '|p0|', np.abs(Pp[0]).round(4))
for nm,X_ in (('h19 p5 all',Y19n),('h22 p4 all',Xs[3]),('mid23 last',x23n)):
    s=X_@Pp; print('%-11s mean %s std %s max|s| %s q99.9 %s'%(nm, s.mean(0).round(3), s.std(0).round(3), np.abs(s).max(0).round(2), np.quantile(np.abs(s),.999,axis=0).round(2)))
for k in DA.kind.unique():
    m=(DA.kind==k).to_numpy(); print('  mid23 last', k, 'max|s|', np.abs(x23n[m]@Pp).max().round(2))
dl=(E_.numpy()@((1+fn)[:,None]*Pp))*(0.304/0.33); print('unembed logit per unit s: max', np.abs(dl).max(0).round(2), 'letters', dl[lid[:3]].round(2).tolist())
def f3(t, sw=2.0, a=2.5, th=2.5): return silu_np(a*sw*t-th)*t/silu_np(a*sw-th)
for K in (0.5,1,1.5,2,3,4): print(K, report(K, f3))
```