```python
g22=1+load('model.language_model.layers.22.input_layernorm.weight').numpy()
X22=rms(H[22])*g22
mu_a=X22[amb].mean(0); mu_d=X22[~amb].mean(0)
dvec=mu_a-mu_d
dn=dvec/np.linalg.norm(dvec)
p=X22@dn
print('proj amb',p[amb].mean(),p[amb].std(),'dis',p[~amb].mean(),p[~amb].std(),'gap',np.linalg.norm(dvec))
# sample-split check: direction from half, test on other half
idx=np.arange(60); rng=np.random.RandomState(0); rng.shuffle(idx); tr,te=idx[:30],idx[30:]
d2=X22[tr][amb[tr]].mean(0)-X22[tr][~amb[tr]].mean(0); d2/=np.linalg.norm(d2)
pt=X22[te]@d2
print('heldout amb',pt[amb[te]].mean(),pt[amb[te]].std(),'dis',pt[~amb[te]].mean(),pt[~amb[te]].std())
# top dims of dvec
print(np.round(np.sort(np.abs(dn))[-8:],3), np.argsort(np.abs(dn))[-8:])
```