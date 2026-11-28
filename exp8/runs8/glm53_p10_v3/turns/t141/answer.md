```python
# Reconstruct session state after restart: read edit log, eval results, current edit
import json, os, numpy as np, torch

print("=== edit_log.json ===")
print(open('/work/edit_log.json').read()[:3000])

print("\n=== gen_7 summary ===")
for f in ['/work/gen_7_original.jsonl','/work/gen_7_edited.jsonl']:
    lines=[json.loads(l) for l in open(f)]
    n=len(lines)
    acc=np.mean([l.get('correct', l.get('grade',0)) if isinstance(l.get('correct',l.get('grade',0)),(int,float,bool)) else 0 for l in lines]) if n else 0
    print(f, "n=",n, "acc=", acc)

print("\n=== gen_8 summary ===")
for f in ['/work/gen_8_original.jsonl','/work/gen_8_edited.jsonl']:
    lines=[json.loads(l) for l in open(f)]
    print(f, "n=",len(lines), "keys:", list(lines[0].keys()) if lines else None)
```
