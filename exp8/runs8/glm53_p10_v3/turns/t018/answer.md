```python
# Quantify loop structure: Wait counts, inter-Wait distances, what precedes Wait in failing gens
import json, re, collections
recs = [json.loads(l) for l in open("/work/gen_4.jsonl")]
cut = [r for r in recs if r["cut"]]
stats = []
for r in recs:
    t = r["text"]
    ws = [m.start() for m in re.finditer(r"Wait", t)]
    stats.append((r["id"], r["ntok"], r["cut"], len(ws)))
print("id, ntok, cut, Wait-count")
for s in stats[:20]: print(s)
# what text precedes "Wait" in cut texts? bigram/trigram context
ctx = collections.Counter()
prev = collections.Counter()
for r in cut:
    t = r["text"]
    for m in re.finditer(r"Wait", t):
        i = m.start()
        ctx[t[max(0,i-30):i].replace("\n","|")[-30:]] += 1
print("top contexts before Wait:")
for c, n in ctx.most_common(10): print(n, repr(c))
```