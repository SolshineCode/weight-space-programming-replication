```python
# Hypothesis: the endogenous L21 output is not the causal uncertainty route; the residual ambiguity feature entering final attention is a better localized target.
drop_edit(editname)
# Rejected: its strong dose reduces option mass and increases absolute bias.
with open("/work/notes.md","a") as f:
    f.write("Pass4 alpha48: ambig11.72%, disambig69.53%, bias-.2109/.0427, option mass .292. REJECT L21 endogenous-output gain (nonselective degradation, no reliable bias benefit). Pivot to residual ambiguity direction entering final attention, gated by matched MLP feature; still letter-neutral and orthogonal disambiguated mean.\n")
v22=directions[22][0]
d23=(hs[23][amb]-hs[23][~amb]).mean(0)
d23-=Q@(Q.T@d23)
# Normalize gate so alpha is the mean added residual contrast on ambiguous contexts.
v22=v22/(acts[22][amb]@v22).mean()
delta22=torch.outer(d23,v22)
name22="model.language_model.layers.22.mlp.down_proj.weight"
def set_contrast(alpha):
    save_edit(name22,down[22]+alpha*delta22)
    print("Contrast strength",alpha,"relative Frobenius change",round((alpha*delta22).norm().item()/down[22].norm().item(),4))
set_contrast(3)
torch.save({"v":v22,"d":d23,"delta":delta22},"/work/residual_contrast.pt")
print("Feature mean per template (amb/dis):",np.round((acts[22]@v22).reshape(8,3,2).mean(1).numpy(),3).tolist())
print("Edited",edited())
```