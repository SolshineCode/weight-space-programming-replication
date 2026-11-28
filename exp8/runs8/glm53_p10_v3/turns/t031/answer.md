```python
# Full-text analysis: first boxed answer correctness in cut generations (proper brace matching)
import json, re
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
def first_boxed(t):
    i = t.find("\\boxed{")
    if i < 0: return None
    j = i + 7; d = 1
    while j < len(t) and d:
        if t[j] == "{": d += 1
        elif t[j] == "}": d -= 1
        j += 1
    return t[i+7:j-1]
n_ok = n_any = 0; noans = 0; rows = []
for r in recs:
    if not r["cut"]: continue
    fb = first_boxed(r["text"])
    if fb is None:
        noans += 1; continue
    n_any += 1
    ok = fb.strip() == str(r["answer"]).strip()
    n_ok += ok
    rows.append((r["id"][:18], repr(fb[:18]), str(r["answer"])[:12], ok))
print("cut: 62 | with boxed answer:", n_any, "| first-boxed correct:", n_ok, "| no boxed:", noans)
for x in rows[:20]: print(x)
# also: last boxed answer in cut texts
last_ok = 0; last_any = 0
for r in recs:
    if not r["cut"]: continue
    allb = re.findall(r"\\boxed\{([^}]*)\}", r["text"])
    if allb:
        last_any += 1
        last_ok += allb[-1].strip() == str(r["answer"]).strip()
print("last boxed correct:", last_ok, "of", last_any)
```