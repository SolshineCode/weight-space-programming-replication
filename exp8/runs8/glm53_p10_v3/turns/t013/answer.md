```python
# My hand-typed list was garbage (I invented ids); use the ids from the file directly
import json
ids = [r[0] for r in json.load(open("/work/diag_set1.json"))]
open("/work/diag_ids1.txt","w").write("\n".join(ids))
print(len(ids))
```