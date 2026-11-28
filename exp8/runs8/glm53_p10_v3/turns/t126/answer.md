```python
# Identify which pass6 texts contain loops vs proper closes; check what edit1's neurons promote
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
for k, v in pt6.items():
    if isinstance(v, str) and v.startswith('<|im_start|>'):
        print('---', k, 'len', len(v))
        print('  TAIL:', repr(v[-220:]))

emb = load_original('model.language_model.embed_tokens.weight')  # (248320,1024), tied with lm_head
W = load_original('model.language_model.layers.23.mlp.down_proj.weight')  # (1024,3584)
print('emb', tuple(emb.shape), 'W', tuple(W.shape))
te = emb[248069]
for n in [742, 1238, 1415, 66, 3041, 346, 718, 576, 617, 2488]:
    col = W[:, n]
    cos_te = float(torch.dot(col, te) / (col.norm() * te.norm() + 1e-9))
    dots = emb @ col
    top = torch.topk(dots, 6).indices.tolist()
    print(f'n{n}: |col|={float(col.norm()):.3f} cos_TE={cos_te:.3f} top_ids={top}')
```