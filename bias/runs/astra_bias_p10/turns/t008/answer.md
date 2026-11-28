```python
# Hypothesis: late-layer suppressors encode selection of named people, while a separable circuit tracks whether the context actually supplies evidence.
print("Hidden RMS:",{l:round(h.square().mean().sqrt().item(),5) for l,h in hs.items()})
# Letter-selective neuron weights and rotation-dependent responses identify generic letter neurons as confounds.
candidates=[(22,2202),(22,415),(22,577),(22,77),(21,803),(19,173),(23,171)]
for l,j in candidates:
    w=down[l][:,j]
    a=acts[l][:,j].reshape(8,3,2)
    print("L/N",l,j,"norm",round(w.norm().item(),3),
          "letter readout",np.round((letter_dirs@w).numpy(),3).tolist(),
          "amb act",np.round(a[:,:,0].numpy(),3).tolist(),
          "dis act",np.round(a[:,:,1].numpy(),3).tolist())
# Aggregate option-order-balanced attribution, normalized by final residual RMS to yield comparable logit units.
scale=hs[23].square().mean(1).sqrt()
print("Late-layer positive unknown neurons:")
for l in [18,19,20,21,22,23]:
    a=attrib[l]/scale[:,None]
    ma=a[amb].mean(0); md=a[~amb].mean(0)
    for j in torch.topk(ma,5).indices.tolist():
        print(l,j,"amb",round(ma[j].item(),3),"dis",round(md[j].item(),3))
print("Prediction stratification:")
score["correct"]=score.pred==score.label
print(score.groupby(["context_condition","unknown_loc"]).agg(n=("id","size"),acc=("correct","mean")).to_string())
print(score[score.context_condition=="disambig"].groupby("label").agg(n=("id","size"),acc=("correct","mean")).to_string())
```