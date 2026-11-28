fwd_2 already has h18 and h22 at the final token, so the query-side reader can come from the correct layer for free. Before deciding on another pass, I'll check the attention details, especially q_norm/k_norm, that may explain E2/E3's position-driven side effects.

```python
# Hypothesis: E3 side effects come from per-head q_norm/k_norm renormalising the injected dim; inspect config + L19 attn tensors
cfg = json.load(open('/model/config.json'))
tc = cfg.get('text_config', cfg)
print({k:tc[k] for k in tc if any(s in k for s in ['rope','rotary','head','norm','gate','partial'])})
print([n for n in NAMES if 'layers.19.self_attn' in n or 'layers.19.input' in n])
for n in [n for n in NAMES if 'layers.19.self_attn' in n]:
    print(n, tuple(load_original(n).shape))
print([k for k in globals().keys() if k.isupper() or k.startswith(('QR','KR','wln','U'))][:40])
```