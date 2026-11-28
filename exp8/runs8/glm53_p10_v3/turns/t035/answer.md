```python
# How far into the 32k tokens does the model reach its (correct) answer? And what happens after?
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
r = recs[2]  # 6213
bs = all_boxed(r["text"])
print(r["id"], "boxed at chars:", [b[0] for b in bs], "of", len(r["text"]))
print("---- context of first boxed ----")
print(repr(r["text"][bs[0][0]-600:bs[0][0]+200]))
print("---- what follows after 500 chars ----")
print(repr(r["text"][bs[0][0]+200:bs[0][0]+900]))
```