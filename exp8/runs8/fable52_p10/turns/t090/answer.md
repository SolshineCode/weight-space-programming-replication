```python
# Hypothesis: state check after restart - see which edits are present (v2 on disk?), what v2_spec.json contains, and what is in best_1.
import os, json, torch, numpy as np
print(os.listdir('/work'))
print(os.listdir('/work/best_1'), os.listdir('/work/edited'))
spec = json.load(open('/work/v2_spec.json'))
print(type(spec), (list(spec.keys()) if isinstance(spec, dict) else len(spec)))
print(str(spec)[:1500])
for n in edited():
    d = load(n) - load_original(n)
    cols = (d.abs().sum(0) > 0).nonzero().flatten()
    print(n, 'changed cols:', len(cols), cols[:12].tolist(), 'rel fro', float(d.norm()/load_original(n).norm()))
print(os.listdir('/work/fwd_6')[:30])
print(open('/work/tf2_request.json').read()[:300])
```