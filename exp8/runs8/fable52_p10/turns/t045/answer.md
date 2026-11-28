```python
# Hypothesis: pass-2/3 data (fwd_3 original, fwd_4 edited) already contain verbatim loop texts usable for a paired 'first occurrence vs k-th repeat' neuron analysis. Inspect what is available.
import numpy as np
print(os.listdir('/work/fwd_4')[:80])
meta=json.load(open('/work/fwd_4/meta.json'))
print({k:(v if not isinstance(v,(list,dict)) or len(str(v))<300 else str(v)[:300]) for k,v in meta.items()})
print([k for k in globals().keys() if not k.startswith('_')][:200])
print(open('/work/eval_prompt_format.txt').read()[:600])
```