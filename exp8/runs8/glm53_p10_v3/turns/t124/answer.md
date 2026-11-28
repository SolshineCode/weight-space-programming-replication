```python
# Inspect the 9 teacher-forced texts and loop-neuron stats source data
import json, numpy as np, torch, os

texts = json.load(open('/work/pass6_texts_a.json')) if os.path.exists('/work/pass6_texts_a.json') else None
if texts:
    for i, t in enumerate(texts if isinstance(texts, list) else texts.get('texts', [])):
        s = t if isinstance(t, str) else json.dumps(t)[:200]
        print(i, len(s), repr(s[:160]))
print('='*30)
pt = json.load(open('/work/pass5_texts.json')) if os.path.exists('/work/pass5_texts.json') else None
print('pass5_texts type:', type(pt).__name__, len(pt) if pt else 0)
print('='*30)
A_loop = globals()['A_loop']
NEGloop = globals()['NEGloop']
print('A_loop', A_loop.shape, 'NEGloop keys:', {k: (v.shape if hasattr(v,'shape') else type(v).__name__) for k,v in NEGloop.items()})
loop_ids = globals()['loop_ids']
print('loop_ids', loop_ids)
d = np.load('/work/fwd_12/mlp_act_23.npy')
print('mlp_act_23', d.shape, d.dtype)
```