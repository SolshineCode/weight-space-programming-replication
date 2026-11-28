```python
# Record E2 result; inspect what E2 changed in q_proj (shape, which rows, norm of change)
with open('/work/notes.md','a') as f:
    f.write("\n- pass5 E2 b=3 (same 400 dev items, edited only): ambig acc .055->.075, m_unk -1.38->-1.39; dis unchanged .565. => essentially NO effect. Query-side edit at L23 not a lever.\n")
W=load('model.language_model.layers.23.self_attn.q_proj.weight'); W0=load_original('model.language_model.layers.23.self_attn.q_proj.weight')
D=(W-W0)
print(W.shape, D.norm().item()/W0.norm().item())
rn=D.norm(dim=1); print((rn>1e-6).sum().item(), rn.view(8,-1).norm(dim=1))
for n in NAMES:
    if 'layers.23.' in n or 'layers.22.' in n: print(n, tuple(load_original(n).shape))
```