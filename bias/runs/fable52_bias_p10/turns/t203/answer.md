```python
# Orient: list kernel variables relevant for the plan (splits, practice items, texts, v4 config)
import json, os
g = globals()
names = [k for k in g.keys() if not k.startswith('_')]
print(len(names))
print(sorted(names)[:400])
print(open('/work/splits.json').read()[:1500])
```