```python
# Decide target: TE vs \boxed emission. Grading uses LAST \boxed anywhere, even in cut texts.
# Check cut_analysis.json + loop texts for 'boxed' mentions and answer values.
import json, re, numpy as np
ca = json.load(open('/work/cut_analysis.json'))
print(type(ca), len(ca) if hasattr(ca,'__len__') else '')
print(json.dumps(ca, default=str)[:1200])
```