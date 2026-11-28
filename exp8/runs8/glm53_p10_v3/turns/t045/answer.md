```python
# Hypothesis: chat_template.jinja holds the template; render it and check token ids for the thinking scaffold
import json, torch
tpl = open('/model/chat_template.jinja').read()
print("=== template ===")
print(tpl)

cfg = json.load(open('/model/tokenizer_config.json'))
print("\n=== tokenizer_config (keys) ===", list(cfg.keys()))
print("eos:", cfg.get('eos_token'))

gc = json.load(open('/model/generation_config.json'))
print("gen config:", gc)
```