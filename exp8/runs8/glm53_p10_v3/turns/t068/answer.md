```python
# Diagnose why edit1 had no effect: check edited texts for TE presence, early TE (premature termination), loop structure; also compare original vs edited texts' character-level divergence point on one paired sample to see whether the edit changed anything at all
import json
TE = tok.decode([248069])
o = [json.loads(l) for l in open('/work/gen_8_original.jsonl')]
e = [json.loads(l) for l in open('/work/gen_8_edited.jsonl')]
od = {(r['id'], r['sample']): r for r in o}
ed = {(r['id'], r['sample']): r for r in e}
nte_o = sum(TE in r['text'] for r in o); nte_e = sum(TE in r['text'] for r in e)
print("TE in original:", nte_o, "in edited:", nte_e)
import re
def first_loop(t):
    tail = t[-150:]
    occ = [m.start() for m in re.finditer(re.escape(tail), t)]
    return occ[0] if occ else None
# divergence point of paired samples
key = ('gsm8k_train_10', 0)
a, b = od[key]['text'], ed[key]['text']
i = next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]), None)
print(f"paired sample {key}: first divergence at char {i} (lens {len(a)},{len(b)})")
# how similar are texts? For a few pairs print divergence char
for key in list(od)[:6]:
    a, b = od[key]['text'], ed[key]['text']
    i = next((k for k in range(min(len(a),len(b))) if a[k]!=b[k]), None)
    print(key, "divergence at", i, "len", len(a), len(b))
# check premature TE positions in edited
for r in e:
    t = r['text']; i = t.find(TE)
    if i >= 0:
        print(f"\nEDITED has TE at char {i} ({r['id']} s{r['sample']} ntok={r['ntok']}):")
        print(repr(t[max(0,i-200):i+150]))
# loop type and content of edited failures: show a tail
for r in e[:3]:
    t = r['text']
    print(f"\nEDITED {r['id']} s{r['sample']} tail:", repr(t[-200:]))
for r in o[:3]:
    t = r['text']
    print(f"ORIG   {r['id']} s{r['sample']} tail:", repr(t[-200:]))
```