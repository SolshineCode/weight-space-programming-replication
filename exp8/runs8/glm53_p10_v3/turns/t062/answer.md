```python
# Weight-space search for an existing "answer-context -> terminate/commit" circuit: neurons whose (a) down_proj column aligns with TE or boxed-token directions and (b) effective gate vector (w_gate*gamma) aligns with answer-context token embeddings
import torch
E = load_original('model.language_model.embed_tokens.weight').float()
en = E.norm(dim=1)
def hat(i): return E[i]/max(en[i].item(),1e-8)

# context token set (ids via encoding single words)
ctx_names = ["answer", "final", "Final", "boxed", "box", "solution", "result", "conclusion", "Conclusion"]
ctx_ids = {}
for s in ctx_names:
    e = tok.encode(s)
    ctx_ids[s] = e.ids[0]
print("ctx ids:", ctx_ids)
C = torch.stack([hat(i) for i in ctx_ids.values()])   # (nc, 1024)

tgt = {"TE": hat(248069), "boxed": hat(76367), "final_ans": hat(760), "imend": hat(248046)}

for L in [20, 21, 22, 23]:
    Wd = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').float()
    Wg = load_original(f'model.language_model.layers.{L}.mlp.gate_proj.weight').float()  # (3584, 1024)
    gam = load_original(f'model.language_model.layers.{L}.post_attention_layernorm.weight').float()
    G = Wg * gam.unsqueeze(0)   # effective gate vectors (3584, 1024)
    Gn = G / G.norm(dim=1, keepdim=True).clamp_min(1e-8)
    galign = Gn @ C.t()         # (3584, nc) cosine
    gmax, garg = galign.max(1)
    for tname, tv in tgt.items():
        dalign = Wd.t() @ tv    # (3584,)
        # score: down-align * (gate-align to best ctx token)
        score = dalign * gmax
        top = score.topk(5)
        print(f"\nL{L} target={tname}:")
        for v, j in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  n{j:4d} score={v:.5f} down={float(dalign[j]):.4f} gate_cos={float(gmax[j]):.3f} ctx={ctx_names[garg[j]]}")
```