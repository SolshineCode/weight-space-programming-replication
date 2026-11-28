```python
# Final analysis: 2-rotation mean (rot0 pass 9 + rot1 pass 10) headline-like metrics per template group; update notes.
import json, numpy as np, pandas as pd
def rd(p): return [json.loads(l) for l in open(p)]
s9o, s9e, s10o, s10e = [rd(f'/work/score_{k}.jsonl') for k in ('9_original','9_edited','10_original','10_edited')]
print(list(s10e[0].keys()))
print({k:(v if not isinstance(v,str) or len(v)<60 else v[:60]) for k,v in s10e[0].items()})
```