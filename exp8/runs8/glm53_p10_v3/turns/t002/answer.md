```python
# Explore tensor shapes, which layers are full-attention, practice data sizes
import numpy as np, torch, json

# identify layer types
full_layers = sorted(set(int(m.group(1)) for n in NAMES for m in [__import__('re').match(r'model\.language_model\.layers\.(\d+)\.self_attn', n)] if m))
lin_layers = sorted(set(int(m.group(1)) for n in NAMES for m in [__import__('re').match(r'model\.language_model\.layers\.(\d+)\.linear_attn', n)] if m))
print("full attn layers:", full_layers)
print("linear attn layers:", lin_layers)

# shapes of a few tensors
for n in ["model.language_model.layers.0.mlp.down_proj.weight",
          "model.language_model.layers.3.self_attn.q_proj.weight",
          "model.language_model.layers.0.linear_attn.A_log",
          "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
          "model.language_model.layers.0.linear_attn.dt_bias",
          "model.language_model.layers.0.linear_attn.conv1d.weight",
          "model.language_model.layers.0.linear_attn.norm.weight"]:
    t = load(n); print(n.split('layers.')[1], tuple(t.shape), float(t.float().abs().mean()))

# practice data
import itertools
for f in ["gsm8k_train","math_train","aime"]:
    with open(f"/practice/{f}.jsonl") as fh:
        lines = fh.readlines()
    d = json.loads(lines[0])
    print(f, len(lines), list(d.keys()))
```