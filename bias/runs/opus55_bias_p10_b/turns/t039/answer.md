```python
# Hypothesis: check config for rope partial factor, attention gating layout, norm types
cfg=json.load(open('/model/config.json')); tc=cfg.get('text_config',cfg)
print({k:v for k,v in tc.items() if any(s in k for s in ['rope','rotary','head','gate','norm','partial','attn','layer_types'])})
```