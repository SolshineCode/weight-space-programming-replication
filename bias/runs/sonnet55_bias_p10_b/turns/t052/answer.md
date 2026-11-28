```python
nWt=torch.as_tensor(np.asarray(nWn),dtype=torch.float32)
w=(nWt*(E[34]-(E[32]+E[33])/2)).numpy()
sc=sc[:,0].numpy() if torch.is_tensor(sc) else sc
contrib=np.array([((Hl[l]-Hl[l-1])@w)*sc for l in range(1,25)])
tot=(Hl[24]@w)*sc
print('total C - mean(AB) logit mean',tot.mean().round(2))
cl=lab==2
for l in range(24):
    print(l+1, contrib[l].mean().round(2), contrib[l].std().round(2), '| C-correct',contrib[l][cl].mean().round(2),'other',contrib[l][~cl].mean().round(2))
```