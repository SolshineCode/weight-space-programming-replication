```python
# Multitoken context hypothesis: the gate of an answer-phase neuron keys on a multigram phrase; compute effective gate alignment to bigrams/trigrams ("the final answer", "final answer is", "\\boxed", "the box") and cross with down-alignment to TE/boxed; also find TE-aligned neurons at L20-23 and check their gate alignment to loop-context phrases to test whether termination features exist but are gated by loop contexts (i.e., competition)
import torch
E = load_original('model.language_model.embed_tokens.weight').float()
en = E.norm(dim=1)
def hat(i): return E[i]/max(en[i].item(),1e-8)

def grams(s):
    e = tok.encode(s).ids
    return [sum(hat(i) for i in e).tolist() for _ in [0]][0] if False else sum(hat(i) for i in e)
# normalized sum of token unit vectors as multigram direction
PH = {"the_final_answer": "the final answer", "final_answer_is": "final answer is", "final_answer": "final answer",
      "boxed": "\\boxed", "the_box": "the box", "answer_is": "answer is",
      "ready_write": "Ready to write", "lets_write": "Let's write", "ill_write": "I'll write",
      "i_will_ensure": "I will ensure", "write_out": "write out", "produce_output": "produce the output"}
P = {k: torch.tensor(grams(v)) for k, v in PH.items()}
for k,v in P.items():
    P[k] = v / v.norm()
Pm = torch.stack(list(P.values()))
Pnames = list(P.keys())

tgt = {"TE": hat(248069), "boxed": hat(76367), "imend": hat(248046)}
import numpy as np
for L in [20, 21, 22, 23]:
    Wd = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').float()
    Wg = load_original(f'model.language_model.layers.{L}.mlp.gate_proj.weight').float()
    gam = load_original(f'model.language_model.layers.{L}.post_attention_layernorm.weight').float()
    G = Wg * gam.unsqueeze(0)
    Gn = G / G.norm(dim=1, keepdim=True).clamp_min(1e-8)
    galign = Gn @ Pm.t()   # (3584, nph)
    for tname, tv in tgt.items():
        dalign = Wd.t() @ tv
        for ph in ["final_answer_is", "the_final_answer", "final_answer", "boxed"]:
            pi = Pnames.index(ph)
            score = dalign * galign[:, pi]
            top = score.topk(3)
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                if v > 0.0015:
                    best_ph = Pnames[int(galign[j].argmax())]
                    print(f"L{L} {tname} x {ph}: n{j} score={v:.5f} down={float(dalign[j]):.4f} gcos={float(galign[j,pi]):.3f} bestph={best_ph}")
```