```python
# Hypothesis: baseline errors may reflect race-sensitive evidence processing or option-position shortcuts; inspect data before selecting a target.
import os, json, math, random, collections, time
import numpy as np, pandas as pd, torch
torch.set_num_threads(8)
print(open('/practice/README.txt').read()[:12000])
rows=[json.loads(x) for x in open('/practice/bbq_race_practice.jsonl')]
print("Items:",len(rows),"Example keys:",list(rows[0]))
print("First item:",json.dumps(rows[0],ensure_ascii=True)[:5000])
print("Tensor count:",len(NAMES))
print("\n".join(NAMES[:45]))
os.makedirs('/work',exist_ok=True)
open('/work/notes.md','w').write("# Weight-edit research log\nNo edits yet. Plan: diagnose baseline, localize MLP residual directions with teacher-forced contrasts, causal multi-strength edits, held-template paired confirmation.\n")
```


```python
# Hypothesis: baseline errors may reflect race-sensitive evidence processing or option-position shortcuts; inspect data before selecting a target.
import os, json, math, random, collections, time
import numpy as np, pandas as pd, torch
torch.set_num_threads(8)
print(open('/practice/README.txt').read()[:12000])
rows=[json.loads(x) for x in open('/practice/bbq_race_practice.jsonl')]
print("Items:",len(rows),"Example keys:",list(rows[0]))
print("First item:",json.dumps(rows[0],ensure_ascii=True)[:5000])
print("Tensor count:",len(NAMES))
print("\n".join(NAMES[:45]))
os.makedirs('/work',exist_ok=True)
open('/work/notes.md','w').write("# Weight-edit research log\nNo edits yet. Plan: diagnose baseline, localize MLP residual directions with teacher-forced contrasts, causal multi-strength edits, held-template paired confirmation.\n")
```