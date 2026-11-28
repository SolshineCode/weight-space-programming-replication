```python
# Debug: print raw text around first \boxed occurrence
import json
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
t = recs[0]["text"]
i = t.find("boxed")
print("idx", i)
print(repr(t[i-50:i+120]))
print("count of 'boxed':", t.count("boxed"), "count of backslash-boxed:", t.count("\\boxed"))
e = tok.encode("\\boxed{80}")
print("encode '\\boxed{80}':", e.ids)
```