```python
# Look at the local grammar of loops: extract 2-3-grams of the repetitive tail of a failing text, and how loops START (transition into first 'Okay, I'll write' loop)
import json, re, collections
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
t = recs[2]["text"]  # 6213
# find loop start: first occurrence of "I'll write" repeated
idxs = [m.start() for m in re.finditer(r"I'll write", t)]
print("I'll write count:", len(idxs), "first at", idxs[0])
print("---- before first loop (chars before idxs[0]) ----")
print(repr(t[max(0,idxs[0]-700):idxs[0]]))
print("---- 500 chars of the loop ----")
print(repr(t[idxs[0]:idxs[0]+500]))
```