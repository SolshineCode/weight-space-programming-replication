```python
# Localize loop start: is repetition driven by the immediately preceding context (recent loop iterations) vs whole history?
import json, re
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
def find_loop(t, block=120, tail=8000):
    s=t[-tail:]; best=(0,None)
    for i in range(0, min(len(s)-block,6000), 20):
        sub=s[i:i+block]; c=s.count(sub)
        if c>best[0]: best=(c,sub)
    return best
# For each cut item, get the strongest loop block; find first occurrence; report position of loop start in text
starts=[]
for l in lines:
    if not l['cut']: continue
    t=l['text']
    c,sub=find_loop(t)
    if c<4: continue
    idxs=[m.start() for m in re.finditer(re.escape(sub), t)]
    first=idxs[0]/len(t)
    starts.append(first)
import numpy as np
print('loop start fraction: min/med/max', round(min(starts),2), round(float(np.median(starts)),2), round(max(starts),2))
print('n', len(starts))
# check: does the loop usually start with "Wait, ..." ? sample first-occurrence contexts
n_wait=0; n=0
for l in lines:
    if not l['cut']: continue
    t=l['text']
    c,sub=find_loop(t)
    if c<4: continue
    idxs=[m.start() for m in re.finditer(re.escape(sub), t)]
    i=idxs[0]
    ctx=t[max(0,i-80):i]
    n+=1
    if 'Wait' in ctx or 'wait' in ctx: n_wait+=1
print('loop blocks preceded by Wait:', n_wait, 'of', n)
# Do the loop texts ever recover (finish with answer despite loop)? finish reasons for cut items
import collections
print(collections.Counter(l['finish'] for l in lines))
# What's the ntok distribution: cut items all at limit?
print('ntok max:', max(l['ntok'] for l in lines))
```