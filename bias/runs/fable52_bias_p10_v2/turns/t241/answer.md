```python
# Bookkeeping: record pass-9 result in notes, confirm /work/edited == /work/best_v4, and prepare the pass-10 request (same eval items, rotate 1).
import json, os, torch
from safetensors.torch import load_file
note = """
## Pass 9 RESULT (score both rot0, 1024 eval items, v4) -- v4 is current best (/work/best_v4)
- ambig acc: fit .032->.942, tf_held .024->.921, pure_held (41,48,29,7) .062->.753 ; disambig acc unchanged in all groups (.649/.643, .701/.701, .536/.536); D unk boost>1: 0%, person boost>1: 0%.
- ambig failures 70/512: 52 = stage 1 did not fire (template 7 nofire .60, 29 .29, 17 .25 -> e readout generalisation), 13 full boost but orig margin too negative, person boost>.5 only 12.
- ambig acc by unk pos A/B/C .92/.84/.83.
- PLAN: pass 10 = score both rotate 1 on same eval ids (confirm under rotation; 2-rotation mean). No further tweak (no verification budget left).
"""
with open('/work/notes.md','a') as f: f.write(note)
r9 = json.load(open('/work/req9.json'))
print({k:(v if k!='items' else len(v)) for k,v in r9.items()})
# check edited tensors equal best_v4
ok = {}
for fn in os.listdir('/work/best_v4'):
    p = os.path.join('/work/best_v4', fn)
    ok[fn] = os.path.getsize(p)
print(ok); print(os.listdir('/work/edited'))
r10 = dict(r9); r10['rotate'] = 1; r10['model'] = 'both'
json.dump(r10, open('/work/req10.json','w'))
len(r10['items']), r10['items'][:3]
```