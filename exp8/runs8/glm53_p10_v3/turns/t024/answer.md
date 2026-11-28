```python
# Read chat template and config to reproduce the exact eval prompt text
import json
tpl = open("/model/chat_template.jinja").read()
print(tpl[:2000])
cfg = json.load(open("/model/config.json"))
print(json.dumps(cfg, indent=0)[:1500])
```