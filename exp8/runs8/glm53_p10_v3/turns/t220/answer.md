```python
# FREE ANALYSIS: resolve mlp_act mapping (is mlp_act_23 layer 23's or layer 22's down input?)
# Reconstruct candidate MLP down-inputs from hidden states: a = silu(x@gate)*(x@up), x = norm(hidden)*post_ln
# Under hypothesis B (shifted): mlp_act_23 = layer 22 MLP input, whose pre-MLP x = norm(h22 + attn22out)*w_post22 ~ approx norm(h22)*w_post22
# Under A: layer 23 MLP input ~ norm(h23)*w_post23
import numpy as np, torch
d='/work/fwd_12'
lens=[293,231,355,323,391,1157,774,475,338]
h22 = np.load(f'{d}/hidden_22.npy').astype(np.float32)
h23 = np.load(f'{d}/hidden_23.npy').astype(np.float32)
a23 = np.load(f'{d}/mlp_act_23.npy').astype(np.float32)

def rmsnorm(x, w, eps=1e-6):
    r = np.sqrt((x**2).mean(-1, keepdims=True)+eps)
    return x/r*w[None,:]

for hyp, hin, lname in [('B:L22', h22, '22'), ('A:L23', h23, '23')]:
    wg = load_original(f'model.language_model.layers.{lname}.mlp.gate_proj.weight').numpy().astype(np.float32)
    wu = load_original(f'model.language_model.layers.{lname}.mlp.up_proj.weight').numpy().astype(np.float32)
    wp = load_original(f'model.language_model.layers.{lname}.post_attention_layernorm.weight').numpy().astype(np.float32)
    r=0; L=lens[r]
    x = rmsnorm(hin[r,:L], wp)
    g = x@wg.T; u_ = x@wu.T
    apred = (g/(1+np.exp(-g)))*u_   # silu(g)*up
    a_true = a23[r,:L]
    # correlation on a subsample of positions and neurons
    subs = np.random.RandomState(0).choice(3584, 300, replace=False)
    A = apred[:, subs].ravel(); B = a_true[:, subs].ravel()
    print(hyp, "corr(apred, a23) =", round(float(np.corrcoef(A,B)[0,1]),3),
          " | ratio medians:", round(float(np.median(np.abs(A))/np.median(np.abs(B))),2))
```