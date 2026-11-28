```python
# Inspect a cut text: does it show repetition? And check text structure/keys
import json, re, collections
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
l=[x for x in lines if x['cut']][0]
t=l['text']
print('id',l['id'],'source',l['source'],'ntok',l['ntok'],'finish',l['finish'],'correct',l['correct'])
print('HEAD:',repr(t[:200]))
print('TAIL:',repr(t[-400:]))
# repetition in tail?
s=t[-8000:]
best=(0,None)
for i in range(0,len(s)-120,20):
    sub=s[i:i+120]; c=s.count(sub)
    if c>best[0]: best=(c,sub)
print('tail 120-char block max count:',best[0], repr(best[1][:100]))
# count of items (cut or not) whose tail has a block repeated >=4
def find_loop(t, block=120, tail=8000):
    s=t[-tail:]; best=(0,None)
    for i in range(0, min(len(s)-block,6000), 20):
        sub=s[i:i+block]; c=s.count(sub)
        if c>best[0]: best=(c,sub)
    return best
n_rep=0; reps=[]
for l in lines:
    c,sub=find_loop(l['text'])
    reps.append(c)
    if c>=4: n_rep+=1
print('items with tail block>=4 repeats:',n_rep,'of',len(lines))
print('rep count distribution:',collections.Counter([r//2*2 for r in reps]))
```