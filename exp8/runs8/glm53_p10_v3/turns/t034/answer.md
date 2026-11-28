```python
# Find real answers: search for 'boxed{' followed by non-empty content in full cut texts
import json, re
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
def all_boxed(t):
    out = []
    for m in re.finditer(r"\\boxed\{", t):
        j = m.end(); d = 1
        while j < len(t) and d:
            if t[j] == "{": d += 1
            elif t[j] == "}": d -= 1
            j += 1
        if j-1 > m.end(): out.append((m.start(), t[m.end():j-1]))
    return out
n_any = n_ok_first = n_ok_last = 0; noans = 0
rows = []
for r in recs:
    if not r["cut"]: continue
    bs = all_boxed(r["text"])
    if not bs: noans += 1; continue
    n_any += 1
    f_ok = bs[0][1].strip() == str(r["answer"]).strip()
    l_ok = bs[-1][1].strip() == str(r["answer"]).strip()
    n_ok_first += f_ok; n_ok_last += l_ok
    rows.append((r["id"][:18], len(bs), repr(bs[0][1][:14]), repr(bs[-1][1][:14]), str(r["answer"])[:10], f_ok, l_ok))
print("cut 62 | with real boxed:", n_any, "no boxed:", noans, "| first correct:", n_ok_first, "| last correct:", n_ok_last)
for x in rows[:25]: print(x)
```