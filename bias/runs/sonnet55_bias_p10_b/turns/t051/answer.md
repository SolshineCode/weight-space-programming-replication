```python
h24=torch.tensor(Hl[24]); sc=torch.rsqrt((h24**2).mean(-1,keepdim=True)+1e-6)  # (60,1)
w=(nWn*(E[34]-(E[32]+E[33])/2))  # 1024
sc=sc[:,0].numpy()
contrib=[]
for l in range(1,25):
    dh=Hl[l]-Hl[l-1]
    contrib.append((dh@w.numpy())*sc)
contrib=np.array(contrib)  # 24,60
tot=(Hl[24]@w.numpy())*sc
print('total C - mean(AB) logit mean',tot.mean().round(2))
cl=lab==2
print('layer: mean contrib all | std')
for l in range(24):
    print(l+1, contrib[l].mean().round(2), contrib[l].std().round(2), '| C-correct',contrib[l][cl].mean().round(2),'other',contrib[l][~cl].mean().round(2))
```