```python
# Hypothesis recall: loop failures driven by specific layer-19 MLP neurons; dump full prior analyses
import json, os, collections
a1 = json.load(open('/work/analysis1.json'))
print('analysis1 keys:', list(a1.keys()))
for k, v in a1.items():
    if k == 'info':
        print('info:', json.dumps(v)[:400]); continue
    if isinstance(v, dict):
        print(k, 'layers:', list(v.keys()))
        for l, rows in v.items():
            print(' layer', l, 'n', len(rows))
            for r in rows[:15]:
                print('   ', [round(x, 3) if isinstance(x, float) else x for x in r])
a3 = json.load(open('/work/analysis3.json'))
print('analysis3 keys:', list(a3.keys()))
for k, v in a3.items():
    print(k, ':', str(v)[:300])
print('--- analysis2 ---')
print(open('/work/analysis2.json').read())
# token ids of interest, decoded safely
for tid in [198, 271, 3286]:
    s = tok.decode([tid])
    safe = all(32 <= ord(c) < 127 for c in s)
    print('tok', tid, repr(s) if safe else 'UNPRINTABLE len %d' % len(s))
# gen_3 summary
lines = [json.loads(l) for l in open('/work/gen_3.jsonl')]
print('gen_3 n', len(lines), 'correct', sum(l['correct'] for l in lines), 'cut', sum(l['cut'] for l in lines))
by = collections.defaultdict(lambda: [0, 0, 0])
for l in lines:
    b = by[l['source']]; b[0] += l['correct']; b[1] += l['cut']; b[2] += 1
print(dict(by))
print('fwd_4:', os.listdir('/work/fwd_4'))
print(open('/work/fwd_4/meta.json').read()[:1500] if os.path.exists('/work/fwd_4/meta.json') else 'no meta')
```