```python
# Hypothesis: none — check q_proj/k_proj/o_proj shapes in full-attention layers, and token lengths for planned pass-4 texts
for n in ['model.language_model.layers.19.self_attn.q_proj.weight','model.language_model.layers.19.self_attn.k_proj.weight','model.language_model.layers.19.self_attn.v_proj.weight','model.language_model.layers.19.self_attn.o_proj.weight','model.language_model.layers.19.self_attn.q_norm.weight','model.language_model.layers.18.linear_attn.in_proj_qkv.weight','model.language_model.layers.18.linear_attn.out_proj.weight','model.language_model.layers.18.linear_attn.in_proj_z.weight']:
    print(n.split('layers.')[1], tuple(load_original(n).shape))
tl=[len(tok.encode(t).ids) for t in [WRAP(m) for m in TF.user_message]]
print(tl)
```