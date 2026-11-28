```python
# Trim the large announcecut texts: cut the prefix body to keep at most the last ~4000 chars before the cut point
import json
d = json.load(open('/work/pass5_texts.json'))
texts, labels = d['texts'], d['labels']
TE = tok.decode([248069]); TS = tok.decode([248068])
probs = {}
for f in ['/practice/gsm8k_train.jsonl', '/practice/math_train.jsonl']:
    for l in open(f):
        p = json.loads(l); probs[p['id']] = p
def nt(t): return len(tok.encode(t).ids)

for i, (t, l) in enumerate(zip(texts, labels)):
    if l[0] != 'announcecut': continue
    # find the TE inside; keep only last 4000 chars of body before it
    j = t.find(TE)
    body_head_end = t.rfind(TS) + len(TS) + 1  # end of assistant scaffold
    if j > body_head_end + 4400:
        cut_body_start = j - 4000
        texts[i] = t[:body_head_end] + "..." + t[cut_body_start:]
toks = [nt(t) for t in texts]
print(f"texts {len(texts)}, total {sum(toks)}, max {max(toks)}")
json.dump({"texts": texts, "labels": labels}, open('/work/pass5_texts.json','w'))
print("TE still present in all announcecut:", all(TE in texts[i] for i,l in enumerate(labels) if l[0]=='announcecut'))
```