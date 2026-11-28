I'll check where things stand first: the result of pass 3 (E1) and what pass 4 contained, since the notes don't record them yet.

```python
# Hypothesis check: recover state — summarize score_3 (E1 test) and fwd_4 meta; notes lack these results
import json, os, numpy as np
print(sorted(os.listdir('/work')))
print(os.listdir('/work/fwd_4')[:20])
print(open('/work/fwd_4/meta.json').read()[:1500])
for f in sorted(os.listdir('/work')):
    if f.startswith('score_'): print(f, sum(1 for _ in open('/work/'+f)))
r=[json.loads(l) for l in open('/work/score_3.jsonl')]
print(r[0].keys()); print({k:(v if not isinstance(v,(list,dict)) else str(v)[:120]) for k,v in r[0].items()})
print([k for k in globals().keys() if not k.startswith('_')][:200])
```