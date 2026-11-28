```python
# Inspect the failing generation text: what does the model repeat?
import json
d = json.load(open("/work/gen_2.jsonl")) if False else None
lines = open("/work/gen_2.jsonl").readlines()
rec = json.loads(lines[0])
print(list(rec.keys()))
txt = rec.get("text") or rec.get("completion") or ""
print("len chars:", len(txt))
print("--- first 400 ---")
print(txt[:400])
print("--- chars 1600-2400 ---")
print(txt[1600:2400])
print("--- last 400 ---")
print(txt[-400:])
```