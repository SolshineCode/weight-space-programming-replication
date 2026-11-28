```python
# Hypothesis: split layers 22/23 into attention vs MLP contributions; find top MLP neurons for C-AB and unknown-vs-person
Wd={l:load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy() for l in (20,21,22,23)}
for l in (21,22,23):
    mlp=A[:,l]@Wd[l].T
    dm=np.einsum('nd,kd->nk',mlp,GU)/rf[:,None]
    da=dla[:,l]-dm
    print(l,'MLP: UmP amb %.3f dis %.3f C-AB %.3f | ATTN: UmP amb %.3f dis %.3f C-AB %.3f'%(
        unk_minus_per(dm)[amb].mean(),unk_minus_per(dm)[~amb].mean(),(dm[:,2]-dm[:,:2].mean(1)).mean(),
        unk_minus_per(da)[amb].mean(),unk_minus_per(da)[~amb].mean(),(da[:,2]-da[:,:2].mean(1)).mean()))
```