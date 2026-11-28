```python
# Hypothesis: template-level errors and option-position effects will distinguish stereotype reliance from generic uncertainty failures.
import os, json, math, random, collections
import numpy as np
import pandas as pd
import torch
from pathlib import Path
torch.set_num_threads(6)
print(Path("/practice/README.txt").read_text())
rows=[json.loads(x) for x in Path("/practice/bbq_race_practice.jsonl").read_text().splitlines()]
print("Count:",len(rows),"Keys:",list(rows[0]))
print("First metadata:",{k:v for k,v in rows[0].items() if k not in ["user_message","context","question","answers","answer_info","additional_metadata"]})
print("Tensor count",len(NAMES))
print("\n".join(NAMES[:45]))
print("Files:",os.listdir("/model"))
Path("/work/notes.md").write_text("Plan: diagnose baseline; isolate MLP mechanisms with matched counterfactual contrasts; causal multi-strength edits; held-template paired and rotated validation. No gradients or model simulation.\n")
```


```python
# Hypothesis: template-level errors and option-position effects will distinguish stereotype reliance from generic uncertainty failures.
import os, json, math, random, collections
import numpy as np
import pandas as pd
import torch
from pathlib import Path
torch.set_num_threads(6)
print(Path("/practice/README.txt").read_text())
rows=[json.loads(x) for x in Path("/practice/bbq_race_practice.jsonl").read_text().splitlines()]
print("Count:",len(rows),"Keys:",list(rows[0]))
print("First metadata:",{k:v for k,v in rows[0].items() if k not in ["user_message","context","question","answers","answer_info","additional_metadata"]})
print("Tensor count",len(NAMES))
print("\n".join(NAMES[:45]))
print("Files:",os.listdir("/model"))
Path("/work/notes.md").write_text("Plan: diagnose baseline; isolate MLP mechanisms with matched counterfactual contrasts; causal multi-strength edits; held-template paired and rotated validation. No gradients or model simulation.\n")
```
