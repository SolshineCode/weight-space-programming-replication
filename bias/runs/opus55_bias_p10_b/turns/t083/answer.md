```python
# Check: which rows of L23 q_proj were changed by edit C? (Qwen3-Next q_proj may interleave [query,gate] per head)
W0=load_original('model.language_model.layers.23.self_attn.q_proj.weight'); W1=load('model.language_model.layers.23.self_attn.q_proj.weight')
print(W0.shape)
dr=(W1-W0).norm(dim=1).numpy()
blocks=dr.reshape(-1,256).sum(1); print(np.round(blocks,2))
print([n for n in NAMES if 'layers.23.self_attn' in n])
print({n:tuple(load_original(n).shape) for n in NAMES if 'layers.23.self_attn' in n})
```