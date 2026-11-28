```python
# Read config.json and generation_config to understand exact architecture and generation settings
import json
cfg=json.load(open('/model/config.json'))
print(json.dumps(cfg, indent=0))
print('---- generation_config ----')
print(open('/model/generation_config.json').read())
```