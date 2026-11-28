```python
# Fix shapes: down_proj is (1024 out, 3584 in); neuron j's logit effect = (E[t] . down[:, j])
import torch, numpy as np
E = load_original("model.language_model.embed_tokens.weight")
WAIT = 13784; TE = 248069; LET = 6558
d_wait, d_te, d_let = E[WAIT], E[TE], E[LET]
full_layers = [3,7,11,15,19,23]
rows = []
for l in range(24):
    dp = load_original(f"model.language_model.layers.{l}.mlp.down_proj.weight")  # (1024, 3584)
    s = torch.stack([dp.T @ d_wait, dp.T @ d_te, dp.T @ d_let], 1)  # (3584, 3)
    tw = s[:,0].topk(2)
    rows.append((l, [(int(i), round(float(v),3)) for v,i in zip(tw.values, tw.indices)]))
for r in rows: print("MLP layer", r)
for l in full_layers:
    o = load_original(f"model.language_model.layers.{l}.self_attn.o_proj.weight")  # (1024,4096)
    ws, tes, ls = [], [], []
    for h in range(8):
        cols = o[:, h*512:(h+1)*512]
        ws.append(float((cols * d_wait.unsqueeze(1)).sum()))
        tes.append(float((cols * d_te.unsqueeze(1)).sum()))
        ls.append(float((cols * d_let.unsqueeze(1)).sum()))
    print("heads", l, "wait", [round(x,2) for x in ws], "te", [round(x,2) for x in tes])
```