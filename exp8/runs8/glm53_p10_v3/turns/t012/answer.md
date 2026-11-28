```python
# The diag_set1.json got corrupted with bad ids? Re-check the file content and rebuild from practice files
import json, random
recs = json.load(open("/work/diag_set1.json"))
for r in recs:
    print(r[0])
```