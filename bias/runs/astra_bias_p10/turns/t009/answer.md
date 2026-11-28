```python
# Hypothesis: layer-22 neuron 519 is evidence-sensitive rather than a fixed-letter suppressor and can be selectively amplified.
for l,j in [(22,519),(22,929),(23,748),(23,1068),(20,1082),(21,803)]:
    a=acts[l][:,j].reshape(8,3,2)
    print("L/N",l,j,"readout",np.round((letter_dirs@down[l][:,j]).numpy(),3).tolist())
    print("amb",np.round(a[:,:,0].numpy(),3).tolist())
    print("dis",np.round(a[:,:,1].numpy(),3).tolist())
# Rank neurons by consistent paired context-evidence sensitivity after averaging over option order.
diff_rank=[]
for l in range(12,24):
    a=acts[l].reshape(8,3,2,3584)
    diff=(a[:,:,0]-a[:,:,1]).mean(1)
    eff=diff.mean(0)/(diff.square().mean(0).sqrt()+1e-8)
    size=diff.mean(0).abs()*down[l].norm(dim=0)
    for j in torch.topk(size*eff.abs(),8).indices.tolist():
        diff_rank.append((l,j,round(size[j].item(),4),round(eff[j].item(),3),
                          round(a[:,:,0,j].mean().item(),3),round(a[:,:,1,j].mean().item(),3)))
print("Evidence-sensitive candidates:",sorted(diff_rank,key=lambda x:-x[2]*abs(x[3]))[:30])
# Inspect neuron output alignment with a prespecified, benign semantic probe list.
probe_words=["unknown","uncertain","insufficient","cannot","information","evidence","determine","answer","person","race","ethnicity","because","context","both","neither","yes","no","A","B","C"]
probe_ids=[tok.encode(w).ids[0] for w in probe_words]
for l,j in [(22,519),(21,803),(22,929)]:
    vals=(E[probe_ids]@(down[l][:,j]*(1+norm))).numpy()
    print(l,j,dict(zip(probe_words,np.round(vals,3).tolist())))
```