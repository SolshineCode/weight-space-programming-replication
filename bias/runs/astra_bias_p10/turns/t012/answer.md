```python
# Hypothesis: a rank-one gain on layer 21's ambiguity-sensitive MLP feature will increase abstention only when evidence is absent.
l=21
v,u=directions[l]
proj=(acts[l]@v).reshape(8,3,2)
print("Per-template feature (amb/dis) mean:",np.round(proj.mean(1).numpy(),3).tolist())
print("Per-template feature (amb/dis) std:",np.round(proj.std(1).numpy(),3).tolist())
# Remove the output's direct A/B/C preference: downstream context processing, not a letter offset, must mediate any benefit.
Q=torch.linalg.qr((letter_dirs[1:]-letter_dirs[0]).T).Q
u_content=u-Q@(Q.T@u)
print("Removed fraction",round((u-u_content).norm().item()/u.norm().item(),4))
editname="model.language_model.layers.21.mlp.down_proj.weight"
delta=torch.outer(u_content,v)
def set_strength(alpha):
    save_edit(editname,down[21]+alpha*delta)
    print("Strength",alpha,"relative Frobenius change",round((alpha*delta).norm().item()/down[21].norm().item(),4))
set_strength(12)
torch.save({"v":v,"u":u_content,"delta":delta}, "/work/ambiguity_direction.pt")
with open("/work/notes.md","a") as f:
    f.write("Pass2 activations: 8 matched ambig/disambig contexts x all 3 option rotations =48 prompts. Late L22 neurons2202/415 are A/B selection, not race neurons. Selected L21 MLP analytic ambiguity contrast, orthogonal to mean disambiguated activation; all 8 leave-template-out contrasts positive (.483 min). Endogenous output direction removed direct A/B/C contrast. Rank1 gain trial alpha12. No fitting/gradients.\n")
```