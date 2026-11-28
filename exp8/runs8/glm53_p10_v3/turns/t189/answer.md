```python
# Recover session state: edit history, gen_7/gen_8 results, current edit delta
import json, numpy as np, torch, os
elog = json.load(open('/work/edit_log.json'))
print("EDIT LOG:")
for e in (elog if isinstance(elog, list) else elog.items()):
    s = json.dumps(e, default=str)
    print(s[:500])
```