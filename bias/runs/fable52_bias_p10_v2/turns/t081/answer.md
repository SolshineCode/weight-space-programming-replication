```python
# Check kernel state: which variables/functions from earlier still exist, and what p5_ids.json holds
import json, os
g = globals()
names = [k for k in g.keys() if not k.startswith('_')]
print(len(names)); print(sorted(names)[:400])
print(os.path.getsize('/work/p5_ids.json'), os.listdir('/work/edited') if os.path.isdir('/work/edited') else None)
p5 = json.load(open('/work/p5_ids.json')); print(type(p5), len(p5), (list(p5.keys()) if isinstance(p5, dict) else p5[:5]))
```