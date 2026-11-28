```python
# Fix schema: use 'text' field; rebuild loop selection and print materials
import json, re
lines=[json.loads(l) for l in open('/work/gen_3.jsonl')]
def find_loop(t, block=120, tail=8000):
    s=t[-tail:]; best=(0,None)
    for i in range(0, min(len(s)-block,6000), 20):
        sub=s[i:i+block]; c=s.count(sub)
        if c>best[0]: best=(c,sub)
    return best
def aclean(x):
    x=''.join(ch if 32<=ord(ch)<127 else ' ' for ch in x)
    return re.sub(r'\s+',' ',x).strip()
cut=[l for l in lines if l.get('cut')]
print('cut-flagged:', len(cut), 'of', len(lines), 'mean ntok', sum(l['ntok'] for l in lines)/len(lines))
by_src={}
for l in lines: by_src.setdefault(l['source'],[0,0,0])
for l in lines:
    by_src[l['source']][0]+=1
    if l['correct']: by_src[l['source']][1]+=1
    if l['cut']: by_src[l['source']][2]+=1
print('source: n, correct, cut:', by_src)
sel=[]
for l in cut:
    c,sub=find_loop(l['text'])
    sub=aclean(sub)
    if c>=4 and len(sub)>=80:
        sel.append((l['id'], aclean(l['problem'])[:120], sub, c))
print('sel problems:', len(sel))
for s in sel: print(s[0], 'count', s[3], 'blklen', len(s[2]), 'blk:', repr(s[2][:100]))
json.dump(sel, open('/work/sel.json','w'))
```