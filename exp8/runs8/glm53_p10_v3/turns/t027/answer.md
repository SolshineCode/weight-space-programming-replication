```python
# Fix boxed extraction with brace matching; compare first boxed answer to reference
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
n_ok = n_any = 0; rows = []
for r in recs:
    fb = first_boxed(r["text"])
    if fb is None: continue
    n_any += 1
    ok = fb.strip() == str(r["answer"]).strip()
    n_ok += ok
    rows.append((r["id"][:18], "FIN" if not r["cut"] else "cut", repr(fb[:16]), str(r["answer"])[:14], ok))
print("with boxed:", n_any, "; correct:", n_ok)
for x in rows: print(x)
```