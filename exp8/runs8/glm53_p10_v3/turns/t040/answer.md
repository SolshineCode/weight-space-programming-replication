```python
# print all added tokens that are special-looking
import json
tc = json.load(open("/model/tokenizer_config.json"))
print(list(tc.keys()))
al = tc.get("added_tokens_decoder")
print(type(al), len(al) if al else None)
if al:
    items = sorted(al.items(), key=lambda kv: int(kv[0]))
    for tid, obj in items:
        print(tid, str(obj)[:100])
```