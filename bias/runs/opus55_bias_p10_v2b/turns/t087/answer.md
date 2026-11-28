Qwen3.5 uses per-head q_norm/k_norm, and Qwen3-Next-style RMSNorms may be parametrized as (1+w). If E2/E3 divided by w instead of (1+w), that alone would garble the readers. Checking the norm weight values.

```python
# Hypothesis: norms are (1+w)-parametrised (mean~0); check, and check what 'wln' was in E3 construction
import numpy as np, torch
for n in ['layers.19.input_layernorm.weight','layers.19.self_attn.q_norm.weight','layers.19.self_attn.k_norm.weight','layers.22.input_layernorm.weight','norm.weight']:
    w = load_original('model.language_model.'+n)
    print(n, 'mean %.3f min %.3f max %.3f' % (w.mean(), w.min(), w.max()))
print('wln' in globals())
for v in ['QR2','KR2','KR','QR','P','C']:
    o = globals()[v]; print(v, type(o).__name__, (list(o.keys())[:6] if isinstance(o,dict) else getattr(o,'shape','')))
```