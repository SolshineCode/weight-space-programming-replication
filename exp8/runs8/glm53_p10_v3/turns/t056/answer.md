```python
# Check whether generation passes still work (they may not need activations) and probe data availability; examine top-TE-aligned neurons at L22/23 for co-alignment with related tokens to understand what those features are
import torch, numpy as np, json, os
print("gen_2 exists:", os.path.exists('/work/gen_2.jsonl'), " gen_4:", os.path.exists('/work/gen_4.jsonl'))
print("fwd dirs:", [f for f in os.listdir('/work') if f.startswith('fwd')])

E = load_original('model.language_model.embed_tokens.weight').float()
en = E.norm(dim=1)
# candidate answer-format token ids
cands = {"TE":248069, "TS":248068, "im_end":248046, "im_start":248045}
for name,i in cands.items():
    print(name, i, "norm", round(en[i].item(),3))
# other tokens that likely encode "end of turn / final answer": find tokens by decoding a few common strings
for s in ["The final answer", "\\boxed", "Final", "answer", "\n\n\n", "Wait", "Okay", "I'll", "I will", "ensure"]:
    e = tok.encode(s)
    print(repr(s), e.ids[:6])

W23 = load_original('model.language_model.layers.23.mlp.down_proj.weight').float()
W22 = load_original('model.language_model.layers.22.mlp.down_proj.weight').float()
eTE = E[248069]/en[248069]
al23 = W23.t() @ eTE  # (3584,)
al22 = W22.t() @ eTE
top23 = al23.topk(20).indices.tolist()
top22 = al22.topk(20).indices.tolist()
print("L23 top TE-aligned neurons:", top23)
print("L22 top TE-aligned neurons:", top22)
# co-alignment of these neurons with other tokens: for token id set, compute W[:,j] dot e_tok for the top neurons
probe_ids = {}
for s in ["\n", "\n\n", "Wait", "Okay", "I'll", "I will", "answer", "boxed"]:
    for tid in tok.encode(s).ids[:3]:
        probe_ids[f"{s}#{tid}"] = tid
print("probe ids:", probe_ids)
for j in top23[:6]:
    row = []
    for nm,i in probe_ids.items():
        ej = E[i]/en[i]
        row.append((nm, round(float(W23[:,j] @ ej),4)))
    print(f"L23 neuron {j}: TE_align={float(al23[j]):.4f}", row)
```