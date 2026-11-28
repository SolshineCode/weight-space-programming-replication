```python
# Hypothesis: none — inspect config for rotary/partial-rotary/attention details
cfg=json.load(open('/model/config.json')); tc=cfg.get('text_config',cfg)
print({k:v for k,v in tc.items() if any(s in k for s in ['rope','rotary','head','attn','attention','layer_types','norm','gate'])})
```