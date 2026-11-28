```python
# Check the 4 real success texts (rows 0,25,50,75) end with \boxed{} and TE analysis of fwd_53 is useless. Plan the next pass:
# We need TE-gap stats along trajectories. But budget: 3 left, all must count. So run the REAL pass 7 now on 100 texts.
import json, numpy as np
texts = json.load(open('/work/pass7_texts.json'))
print(len(texts), sum(len(t) for t in texts))
print("row0 head", repr(texts[0][:50]), "tail", repr(texts[0][-30:]))
print("row75 tail", repr(texts[75][-40:]))
print("row99 tail", repr(texts[99][-40:]))
```