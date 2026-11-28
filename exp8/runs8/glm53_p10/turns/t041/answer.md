```python
# Recover state: print notes, analysis files, and kernel variables after restart
import json, os, glob
print(open('/work/notes.md').read())
print('---FILES---')
for f in sorted(glob.glob('/work/*')):
    print(f, os.path.getsize(f) if os.path.isfile(f) else 'DIR')
for f in ['analysis1.json','analysis2.json','analysis3.json','dec_positions.json','diag_ids.json']:
    p = '/work/'+f
    if os.path.exists(p):
        d = json.load(open(p))
        print('---', f, type(d), (list(d.keys())[:20] if isinstance(d,dict) else f'len {len(d)}'))
print('---KERNEL VARS---')
print([v for v in dir() if not v.startswith('_') and v not in ('json','os','glob')])
``````python
# Print compact summaries of the analysis files and gen_3 failure counts
import json
for f in ['analysis1.json','analysis2.json','analysis3.json','dec_positions.json']:
    d = json.load(open('/work/'+f))
    s = json.dumps(d)
    print('===', f, 'len', len(s))
    print(s[:1500])
    print('...')
```