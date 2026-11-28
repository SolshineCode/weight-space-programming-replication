```python
# Test whether save_edit exists and whether generation passes work; meanwhile, identify MLP neurons at L22/23 whose down_proj column aligns with the ANSWER-PHASE tokens (The-final-answer, boxed, TE) but ANTI-aligns with loop tokens (Wait, Okay, I'll, I will)
import torch, numpy as np

E = load_original('model.language_model.embed_tokens.weight').float()
en = E.norm(dim=1)
def hat(i): return E[i]/en[i]

# token direction sets (use token-level embeddings of key tokens)
loop_ids = []
for s in ["Wait", ", wait", "Okay", ", okay", "I'll", "I will", "ensure", "Let's", "hmm", "Hmm"]:
    loop_ids += tok.encode(s).ids[:2]
loop_ids = sorted(set(loop_ids))
end_ids = [248069, 248046] + tok.encode("The final answer is \\boxed").ids + tok.encode("\n\n\n").ids[:1]
end_ids = sorted(set(end_ids))
print("loop ids:", loop_ids)
print("end ids:", end_ids)

for L in [21, 22, 23]:
    W = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').float()
    A_end = torch.stack([W.t() @ hat(i) for i in end_ids])    # (n_end, 3584)
    A_loop = torch.stack([W.t() @ hat(i) for i in loop_ids])  # (n_loop, 3584)
    score = A_end.mean(0) - A_loop.mean(0)
    top = score.topk(10)
    print(f"\nL{L} top (end-align minus loop-align) neurons:")
    for v, j in zip(top.values.tolist(), top.indices.tolist()):
        print(f"  n{j:4d} score={v:.4f} end_mean={float(A_end[:,j].mean()):.4f} loop_mean={float(A_loop[:,j].mean()):.4f}")
```