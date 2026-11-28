```python
# Recover state after restart: inspect notes, analysis files, gen results
import json, os, glob
print(open('/work/notes.md').read())
print('---FILES---')
for f in sorted(glob.glob('/work/*')):
    print(f, os.path.getsize(f) if os.path.isfile(f) else 'DIR')
for f in ['analysis1.json','analysis2.json','analysis3.json','dec_positions.json','diag_ids.json']:
    p = '/work/'+f
    if os.path.exists(p):
        d = json.load(open(p))
        s = json.dumps(d)
        print('===', f, 'type', type(d).__name__, 'len', len(s))
        print(s[:1200])
        print('...')
# gen_3 results summary
if os.path.exists('/work/gen_3.jsonl'):
    lines = [json.loads(l) for l in open('/work/gen_3.jsonl')]
    print('=== gen_3:', len(lines), 'items; keys:', list(lines[0].keys()))
    from collections import Counter
    if 'grade' in lines[0]:
        print(Counter([l.get('grade') for l in lines]))
    if 'failure' in lines[0]:
        print(Counter([l.get('failure') for l in lines]))
print('---KERNEL VARS---')
print([v for v in dir() if not v.startswith('_') and v not in ('json','os','glob')])
```