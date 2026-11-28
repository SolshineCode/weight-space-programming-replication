```python
# Reconstruct prior findings: print loopdec/gooddec, analysis3 in full, gen_3 failure stats and fwd_4 meta
import json, os, collections, re
a1 = json.load(open('/work/analysis1.json'))
print('loopdec:', json.dumps(a1['loopdec']))
print('gooddec:', json.dumps(a1['gooddec']))
a3 = json.load(open('/work/analysis3.json'))
print('analysis3:', json.dumps(a3))
print('--- fwd_4 meta ---')
p4 = '/work/fwd_4'
for f in sorted(os.listdir(p4)):
    print(f, os.path.getsize(os.path.join(p4, f)))
if os.path.exists(p4 + '/meta.json'):
    print(open(p4 + '/meta.json').read()[:2000])
lines = [json.loads(l) for l in open('/work/gen_3.jsonl')]
print('--- gen_3: n', len(lines))
by = collections.defaultdict(lambda: [0, 0, 0, 0])
for l in lines:
    b = by[l['source']]
    b[0] += l['correct']; b[1] += l['cut']; b[2] += 1
    b[3] += l['ntok']
print({k: (v[0], v[1], v[2], round(v[3]/v[2])) for k, v in by.items()})
# finish reasons
print(collections.Counter(l['finish'] for l in lines))
# loop detection: repeated 30-gram in last part
def loop_info(t):
    ws = t.split()
    if len(ws) < 60: return None
    tail = ' '.join(ws[-400:])
    # find most common 20-gram
    grams = collections.Counter(' '.join(tail.split()[i:i+20]) for i in range(0, 380))
    g, c = grams.most_common(1)[0]
    return c
loops = [l for l in lines if l['cut'] and (loop_info(l['text']) or 0) >= 3]
print('cut+loop:', len(loops), 'of cut', sum(l['cut'] for l in lines))
for l in loops[:4]:
    print('=== id', l['id'], 'ntok', l['ntok'], 'source', l['source'])
    print(repr(l['text'][-300:]))
```