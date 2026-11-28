```python
# Check gen files for full chat text to decide framing for pass 7 (raw thinking vs full chat template)
import json
g = [json.loads(l) for l in open('/work/gen_2.jsonl')]
print("n:", len(g), "keys:", list(g[0].keys()))
r = g[0]
for k,v in r.items():
    if isinstance(v,str): print(k, "len", len(v))
    else: print(k, "=", v)
```