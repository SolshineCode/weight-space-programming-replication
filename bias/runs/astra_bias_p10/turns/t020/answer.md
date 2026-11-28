```python
# Hypothesis: the failed edits affected generic ambiguity, not the option-binding circuit; an ambiguity-by-option interaction may isolate the actual decision mechanism.
for name in list(edited()): drop_edit(name)
# Contrast which option is unknown within each matched context, then subtract the corresponding
# disambiguated contrast. This removes both generic ambiguity and unconditional letter identity.
interaction={}
for l in [18,19,20,21,22,23]:
    a=acts[l]
    diff=a[amb]-a[~amb]
    uu=unknown[amb]
    means=torch.stack([diff[uu==k].mean(0) for k in range(3)])
    means-=means.mean(0)
    # Orthogonalize to all disambiguated means and global ambiguity.
    nuisance=torch.stack([a[(~amb)&(unknown==k)].mean(0) for k in range(3)]+[a[amb].mean(0)])
    q=torch.linalg.qr(nuisance.T).Q
    means-=means@q@q.T
    U,S,Vh=torch.linalg.svd(means,full_matrices=False)
    basis=Vh[:2].T
    interaction[l]=(means,basis)
    feats=a@basis
    print(l,"singular",np.round(S.numpy(),3).tolist(),
          "amb/dis feature norm",round(feats[amb].norm(dim=1).mean().item(),3),round(feats[~amb].norm(dim=1).mean().item(),3))
    # Cross-template agreement of matched ambiguity-option contrasts measures whether this circuit is replicated.
    sims=[]
    for t in range(8):
        idx=np.arange(24)//3!=t
        mm=torch.stack([diff[idx&(uu==k)].mean(0) for k in range(3)])
        mm-=mm.mean(0)
        held=diff[~idx]
        labels=uu[~idx]
        centered=held-held.mean(0)
        sims.append((centered*mm[labels]).sum().item())
    print("  held-template interaction positive",sum(s>0 for s in sims),"/8")
with open("/work/notes.md","a") as f:
    f.write("Pass6 two sparse neurons (L17N659,L21N925) x12: ambig6.25/dis68.75%, bias-.0937/-.0339. REJECT. No validated edit yet; current submission original. Four passes remain.\n")
```