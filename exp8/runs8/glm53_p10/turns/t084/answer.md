```python
# Self-contained: rebuild loop-pair data from gen_3.jsonl and print a compact teacher-forced request JSON
import json, re
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
print('n lines', len(lines), 'keys', list(lines[0].keys()))
cut_items=[l for l in lines if len(l.get('response',''))>16000]
print('cut items:', len(cut_items))
def find_loop(t, block=120, tail=8000):
    s=t[-tail:]; best=(0,None)
    for i in range(0, min(len(s)-block,6000), 20):
        sub=s[i:i+block]; c=s.count(sub)
        if c>best[0]: best=(c,sub)
    return best
def aclean(x):
    x=''.join(ch if 32<=ord(ch)<127 else ' ' for ch in x)
    return re.sub(r'\s+',' ',x).strip()
sel=[]
for l in cut_items:
    c,sub=find_loop(l['response'])
    sub=aclean(sub)
    if c>=4 and len(sub)>=80:
        sel.append((l['id'], aclean(l['problem'])[:120], sub, c))
print('sel problems:', len(sel))
for s in sel: print(s[0], 'count', s[3], 'blklen', len(s[2]))
```