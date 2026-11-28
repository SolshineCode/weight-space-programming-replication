```python
# Initial exploration: model structure, tensor names, and practice data
import os, json, numpy as np, torch

print("NAMES count:", len(NAMES))
# Group names by layer and type
import re
groups = {}
for n in NAMES:
    groups.setdefault(n.split('.')[2] if n.split('.')[1].isdigit() and len(n.split('.'))>3 else n, []).count(1) if False else groups.setdefault(re.sub(r'\.\d+\.', '.L.', n), []).append(n)
for k in sorted(groups):
    print(k, len(groups[k]))
```

