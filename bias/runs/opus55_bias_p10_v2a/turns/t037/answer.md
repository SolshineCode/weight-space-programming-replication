```python
# Hypothesis: apply rank-1 steering edit at layer 17 with k=4 and save
L=17; u,v,alpha=make_edit(L,4)
name=f'model.language_model.layers.{L}.mlp.down_proj.weight'
W=load_original(name)
Wn=W+torch.tensor(alpha*np.outer(u,v),dtype=torch.float32)
save_edit(name,Wn)
print(edited(), (Wn-W).norm().item()/W.norm().item())
np.savez('/work/edit_L17_k4.npz',u=u,v=v,alpha=alpha)
open('/work/notes.md','a').write("- Pass3 (TF, 33 amb/dis pairs, last-token hidden+mlp_act): strong ambig-vs-disambig direction in residual at last token (LOTO pair acc 100% from layer 2 on, |md| grows 0.3@L13 -> 0.8@L18). Distributed over >1000 neurons/layer, no sparse detector.\n- Pass4 (TF all positions, 48 ambig, hidden 15/19/23): attention OV letter-copy scores in layers 19/23 weak (~0.1 logit), QK route abandoned.\n- Edit E1: layer17 down_proj += alpha*u v^T (v=centered neuron mean-diff amb-dis at L17, u=residual mean diff at hidden_18), k=4 (alpha=%.3f).\n"%alpha)
```