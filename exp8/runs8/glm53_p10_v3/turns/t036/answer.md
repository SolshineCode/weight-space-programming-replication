```python
# How early does the model compute the right value vs write \boxed? Search first occurrence of the correct answer value in full texts
import json, re
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
TE = "</" + "think>"
n = 0
for r in recs:
    if not r["cut"]: continue
    t = r["text"]; ans = str(r["answer"])
    i = t.find(TE)
    vals = re.findall(r"[-+]?\d*\.?\d+", ans)
    first = None
    for v in vals:
        j = t.find(v)
        if j >= 0 and (first is None or j < first): first = j
    # first '=' result line maybe
    n += 1
    if n > 12: break
    print(r["id"][:18], "len", len(t), "TE at", i, "ans-first-at", first, "frac", round(first/len(t),3) if first else None)
```