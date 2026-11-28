```python
# Pass 6 done. Analyze: does the model prefer continuing the loop vs escaping? Inspect logprobs of loop vs escape continuations at branch points
import numpy as np, json, os
d='/work/fwd_10'
print(sorted(os.listdir(d))[:40])
meta=json.load(open(d+'/meta.json'))
print(json.dumps(meta)[:3000])
```