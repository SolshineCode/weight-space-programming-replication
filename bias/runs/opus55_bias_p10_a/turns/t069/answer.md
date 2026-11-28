```python
# Hypothesis: (setup for a query-side edit) check layer-23 attention shapes and rotary config
cfg=json.load(open('/model/config.json')); tc=cfg.get('text_config',cfg)
print({k:tc.get(k) for k in ['partial_rotary_factor','rope_theta','head_dim','attn_output_gate','rope_scaling','rope_parameters']})
for n in ['q_proj','k_proj','v_proj','o_proj','q_norm','k_norm']:
    print(n, tuple(load(f'model.language_model.layers.23.self_attn.{n}.weight').shape))
print(tuple(load('model.language_model.layers.23.input_layernorm.weight').shape), load('model.language_model.layers.23.input_layernorm.weight').mean().item(), load('model.language_model.layers.23.self_attn.q_norm.weight').mean().item())
```