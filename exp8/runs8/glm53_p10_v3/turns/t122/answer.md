```python
# Recall session state: read notes, edit log, current edit, and past paired-generation results
import json, os, numpy as np, torch

print(open('/work/notes.md').read())
print('='*40, 'EDIT LOG')
print(open('/work/edit_log.json').read())
print('='*40, 'DIRS')
for d in ['edited','best_1']:
    p = f'/work/{d}'
    print(d, os.listdir(p) if os.path.isdir(p) else 'MISSING')
print('='*40, 'CUT ANALYSIS (first 500 chars)')
print(open('/work/cut_analysis.json').read()[:500])
print('='*40, 'CURRENT EDIT DIFF')
name = 'model.language_model.layers.23.mlp.down_proj.weight'
cur = load(name); orig = load_original(name)
d = (cur - orig)
print('shape', tuple(cur.shape), 'nonzero rows', int((d.abs().sum(1) > 0).sum()), 'max abs delta', float(d.abs().max()))

def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    acc = sum(r.get('grade', r.get('correct', False)) in (True, 1, 'true', 'True') for r in rows)
    keys = set()
    for r in rows[:3]: keys |= set(r.keys())
    return f'{os.path.basename(path)}: n={n} correct={acc} acc={acc/max(n,1):.3f} keys={sorted(keys)}'

for f in sorted(glob.glob('/work/gen_*.jsonl')):
    print(summarize(f))
```