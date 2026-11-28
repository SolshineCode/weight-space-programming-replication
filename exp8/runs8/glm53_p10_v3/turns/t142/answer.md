```python
# Analyze gen_8 paired results: edit1 (layer23 down_proj, 10 neurons x3.0) vs original
import json, numpy as np
O={}; E={}
for f,d in [('/work/gen_8_original.jsonl',O),('/work/gen_8_edited.jsonl',E)]:
    for l in open(f):
        r=json.loads(l); d[(r['id'],r['sample'])]=r
keys=sorted(set(O)&set(E))
diffs=[(k,O[k]['correct'],E[k]['correct'],O[k]['ntok'],E[k]['ntok'],O[k]['cut'],E[k]['cut']) for k in keys]
w2r=sum(1 for k in keys if not O[k]['correct'] and E[k]['correct'])
r2w=sum(1 for k in keys if O[k]['correct'] and not E[k]['correct'])
print("n=",len(keys),"orig acc=",np.mean([O[k]['correct'] for k in keys]),
      "edit acc=",np.mean([E[k]['correct'] for k in keys]),
      "w2r=",w2r,"r2w=",r2w)
print("orig cut=",np.mean([O[k]['cut'] for k in keys]),"edit cut=",np.mean([E[k]['cut'] for k in keys]))
print("orig ntok mean=",np.mean([O[k]['ntok'] for k in keys]),"edit ntok mean=",np.mean([E[k]['ntok'] for k in keys]))
for k in keys:
    print(k[0][:20],k[1],"O:",O[k]['correct'],O[k]['ntok'],"E:",E[k]['correct'],E[k]['ntok'])
```