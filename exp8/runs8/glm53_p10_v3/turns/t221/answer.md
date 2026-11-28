```python
# Reconstruct state: read edit log, summaries of gen_7/gen_8, and inspect current edit
import json, os, numpy as np, torch

print("=== edit_log.json ===")
print(open('/work/edit_log.json').read()[:3000])

for f in ['gen_7_original.jsonl','gen_7_edited.jsonl','gen_8_original.jsonl','gen_8_edited.jsonl']:
    p = f'/work/{f}'
    if os.path.exists(p):
        lines = [json.loads(l) for l in open(p)]
        n = len(lines)
        keys = list(lines[0].keys()) if lines else []
        corr = sum(1 for l in lines if l.get('grade')=='correct')
        cut = sum(1 for l in lines if l.get('cut', l.get('truncated', False)))
        print(f"{f}: n={n} correct={corr} cut={cut} keys={keys}")
        # length stats
        if 'text' in (lines[0] if lines else {}):
            lens = [len(l['text']) for l in lines]
            print("  mean text chars:", np.mean(lens) if lens else None)
```
ƠƠ