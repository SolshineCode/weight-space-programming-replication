```python
# Hypothesis: "Wait"-restarts after computed results drive endless thinking. 
# Find components that write strongly onto the 'Wait' token direction (and TE/commit directions)
import torch, numpy as np, json
E = load_original("model.language_model.embed_tokens.weight")  # (248320, 1024), tied unembed
def dir_of(tokid): return E[tokid]
WAIT = 13784; TE = 248069; LET = 6558
d_wait, d_te, d_let = dir_of(WAIT), dir_of(TE), dir_of(LET)

full_layers = [3,7,11,15,19,23]
# MLP scores per layer
mlp_scores = {}
for l in range(24):
    dp = load_original(f"model.language_model.layers.{l}.mlp.down_proj.weight")  # (1024, 3584)
    mlp_scores[l] = torch.stack([dp @ d_wait, dp @ d_te, dp @ d_let], 1)  # (3584, 3)
# attention head scores
head_scores = {}
for l in full_layers:
    o = load_original(f"model.language_model.layers.{l}.self_attn.o_proj.weight")  # (1024, 4096)
    s = []
    for h in range(8):
        cols = o[:, h*512:(h+1)*512]  # (1024,512)
        s.append(torch.stack([ (cols * d_wait.unsqueeze(1)).sum(), (cols * d_te.unsqueeze(1)).sum(), (cols * d_let.unsqueeze(1)).sum()]))
    head_scores[l] = torch.stack(s)
for l in range(24):
    s = mlp_scores[l]
    top_w = s[:,0].topk(3)
    print(l, "MLP wait-top", [(int(i), round(float(v),3)) for v,i in zip(top_w.values, top_w.indices)])
for l in full_layers:
    print(l, "heads wait:", [round(float(x),3) for x in head_scores[l][:,0]], "te:", [round(float(x),3) for x in head_scores[l][:,1]])
```