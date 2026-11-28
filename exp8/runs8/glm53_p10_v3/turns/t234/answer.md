```python
# Identify fwd rows/texts, validate TE-logit formula, inspect post-TE behavior in gen_7/gen_4 successes
import numpy as np, json, os

for d in ['fwd_11','fwd_12']:
    s = open(f'/work/{d}/meta.json').read()
    print(d, 'meta head:', s[:300].replace('\n',' '), '\n')

TC = chr(60)+'/'+'think'+chr(62)
for fn in ['/work/gen_7_original.jsonl','/work/gen_4.jsonl']:
    for l in open(fn):
        r = json.loads(l)
        t = r['text']
        i = t.find(TC)
        if i >= 0:
            print(f"--- {r['id']} s{r['sample']} correct={r['correct']} cut={r['cut']} ntok={r['ntok']}")
            print("  beforeTE:", repr(t[max(0,i-150):i]))
            print("  after TE:", repr(t[i:i+200]))
```