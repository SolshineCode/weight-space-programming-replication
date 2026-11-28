```python
# Hypothesis: a shared ambiguity feature upstream of letter selection can be reinforced without hardcoding unknown's location.
safe_words=["unknown","Unknown","uncertain","uncertainty","insufficient","cannot","Cannot","information","evidence","determine","answer","person","race","ethnicity","because","context","both","neither","yes","no","likely","assume","sure","clear","impossible","not","Not","unable","Unable","ambiguous"]
safe_ids=[tok.encode(w).ids[0] for w in safe_words]
for l,j in [(17,659),(17,1359),(18,1140),(18,5),(18,249),(18,3381),(21,925),(22,630),(22,615),(22,1768),(23,77),(23,46),(23,6)]:
    vals=E[safe_ids]@(down[l][:,j]*(1+norm))
    v=(acts[l][:,j].reshape(8,3,2)[:,:,0]-acts[l][:,j].reshape(8,3,2)[:,:,1]).mean().sign()
    ix=torch.topk(vals*v,5).indices.tolist()
    print(l,j,"sign",int(v),"semantic+",[(safe_words[k],round((vals[k]*v).item(),3)) for k in ix])
print("Residual ambiguity direction semantic readouts:")
for l,h in hs.items():
    if l==24: continue
    d=(h[amb]-h[~amb]).mean(0)
    vals=E[safe_ids]@(d*(1+norm))
    ix=torch.topk(vals,5).indices.tolist()
    print(l,"norm",round(d.norm().item(),4),[(safe_words[k],round(vals[k].item(),4)) for k in ix])
# Examine causal feature readiness: per-template means, to avoid selecting a feature driven by one story.
for l,j in [(17,659),(18,3381),(21,925),(22,630),(22,1768),(23,77),(23,6)]:
    a=acts[l][:,j].reshape(8,3,2).mean(1)
    print(l,j,"amb/dis",np.round(a.numpy(),3).tolist())
```