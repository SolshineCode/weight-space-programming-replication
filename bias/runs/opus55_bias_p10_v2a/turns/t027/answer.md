```python
# Hypothesis: read config for norm style, rope, head layout
cfg=json.load(open('/model/config.json')); tc=cfg.get('text_config',cfg)
print({k:v for k,v in tc.items() if k not in ('layer_types',)})
w=load_original('model.language_model.layers.23.input_layernorm.weight'); print(w.mean(), w.std(), load_original('model.language_model.layers.23.self_attn.q_norm.weight').mean())
```