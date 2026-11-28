```python
# Hypothesis: E1 = amplify writes along per-layer ambiguity direction d_(l+1) in attn-out and MLP-down of layers 13-20 by factor (1+alpha)
dirs={}
for l in range(13,21):
    dl=Hf[l+1][isA].mean(0)-Hf[l+1][~isA].mean(0); dirs[l]=dl/np.linalg.norm(dl)
def attn_name(l):
    return f'model.language_model.layers.{l}.self_attn.o_proj.weight' if l in (3,7,11,15,19,23) else f'model.language_model.layers.{l}.linear_attn.out_proj.weight'
def apply_E1(alpha, layers=range(13,21)):
    for l in layers:
        dv=torch.tensor(dirs[l])
        for nm in (attn_name(l), f'model.language_model.layers.{l}.mlp.down_proj.weight'):
            W0=load_original(nm)
            W=W0+alpha*torch.outer(dv, dv@W0)
            save_edit(nm,W)
import torch
apply_E1(1.5)
print(edited())
nm=attn_name(15); W0=load_original(nm); W1=load(nm); print(W0.shape, ((W1-W0).norm()/W0.norm()).item())
```