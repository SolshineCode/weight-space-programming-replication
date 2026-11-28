```python
drop_edit_names=edited()
for n_ in drop_edit_names: drop_edit(n_)
print(edited())
act23=np.load('/work/fwd_3/mlp_act_23.npy')[:,0,:].astype(np.float32)
mu=act23.mean(0); sd=act23.std(0)
cv=np.abs(mu)/(sd+1e-6)
cand_=np.argsort(-np.abs(mu))[:40]
print([(int(j),round(float(mu[j]),2),round(float(sd[j]),2)) for j in cand_[:15]])
# stable neurons: high |mu|, low sd
stab=np.argsort(-(np.abs(mu)/(sd+1e-3)))[:10]
print([(int(j),round(float(mu[j]),3),round(float(sd[j]),3)) for j in stab])
print('|w|',np.linalg.norm(w),'sc mean',sc.mean())
```