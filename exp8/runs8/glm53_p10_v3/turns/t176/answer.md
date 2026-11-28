```python
# Collect real successful (TE-emitting) generations from all gen files for pass-7 diagnostic
import json, numpy as np, glob
TE=248069
succ=[]
for f in glob.glob('/work/gen_*.jsonl'):
    for line in open(f):
        r=json.loads(line)
        t=r.get('text','')
        e=np.array(tok.encode(t).ids) if t else []
        tepos=np.where(e==TE)[0] if len(e) else []
        if len(tepos) and r.get('ntok',0)<30000:
            succ.append((f.split('/')[-1], r['id'], r.get('sample'), int(tepos[0]), len(e), r.get('correct'), r.get('pred'), r.get('answer')))
print("texts containing TE:")
for s in succ: print(s)
```