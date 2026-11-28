```python
# Hypothesis: generic ambiguity directions failed causally; a sparse evidence-sensitive uncertainty circuit may have a different downstream effect.
drop_edit(name22)
with open("/work/notes.md","a") as f:
    f.write("Pass5 L22 residual contrast alpha3: ambig4.69->7.03%, disambig69.53->67.97%, bias0->-.1484. REJECT: no evidence of selective repair. Both correlated ambiguity directions were not causal uncertainty levers.\n")
# Inspect known evidence-sensitive neurons' output-vector similarities to locate the sparse shared circuit.
cand=[(17,659),(17,1359),(18,3381),(18,1140),(21,925),(22,630),(22,615),(22,1768)]
for l,j in cand:
    w=down[l][:,j]
    sims=(down[l].T@w)/(down[l].norm(dim=0)*w.norm())
    print(l,j,"nearby",[(int(i),round(sims[i].item(),3)) for i in torch.topk(sims,5).indices])
# Individual L17 neuron659 has positive ambiguity contrast in 7/8 stories and supports "unknown"/"insufficient";
# L21 neuron925 has positive contrast in all8 and supports unknown/uncertainty. Test only these existing pathways.
sparse_spec={17:[659],21:[925]}
def set_sparse(strength):
    for name in list(edited()): drop_edit(name)
    for l,idx in sparse_spec.items():
        w=down[l].clone()
        w[:,idx]*=strength
        save_edit(f"model.language_model.layers.{l}.mlp.down_proj.weight",w)
        print(l,idx,"column multiplier",strength,"relative delta",round((w-down[l]).norm().item()/down[l].norm().item(),3))
set_sparse(12)
```