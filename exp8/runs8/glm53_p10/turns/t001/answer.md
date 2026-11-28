I'll start by exploring the model structure, tensor names, and practice data.```python
# Explore model structure, tensor names and shapes
import os, json, numpy as np, torch
print("NAMES count:", len(NAMES))
for n in NAMES[:5]: print(n)
# group by layer
import re
from collections import Counter
pat = Counter()
for n in NAMES:
    m = re.search(r'\.(\d+)\.', n)
    if m:
        pat[re.sub(r'\.\d+\.', '.L.', n)] += 1
    else:
        pat[n] += 1
for k,v in sorted(pat.items()): print(k)
print([n for n in NAMES if 'lm_head' in n or 'norm' in n][:10])
print("edited():", edited())
print("work dir:", os.listdir('/work'))
print("model dir:", os.listdir('/model')[:20])
```
</!-->
