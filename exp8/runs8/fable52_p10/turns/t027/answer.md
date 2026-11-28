```python
# Find the exact final-norm convention by testing variants against the returned top-k logprob differences at several positions.
def variants(i,t,ids):
    h=torch.tensor(np.asarray(H24[i,t],dtype=np.float32)); r=torch.sqrt((h*h).mean()+1e-6)
    return {'g': E[ids]@(h/r*g), '1+g': E[ids]@(h/r*(1+g)), 'raw': E[ids]@h, 'nonorm_g': E[ids]@(h*g)}
print('g stats', g.mean().item(), g.std().item(), g.min().item(), g.max().item())
errs={k:[] for k in ['g','1+g','raw','nonorm_g']}
for (i,t) in [(4,366),(0,257),(3,188),(7,314),(1,100),(2,120)]:
    ids=torch.tensor(tki[i,t,:20].astype(np.int64)); ref=tkl[i,t,:20]-tkl[i,t,0]
    for k,v in variants(i,t,ids).items():
        d=(v-v[0]).numpy(); errs[k].append(float(np.abs(d-ref).mean()))
print({k:np.round(v,2).tolist() for k,v in errs.items()})
```