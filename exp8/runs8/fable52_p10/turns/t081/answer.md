```python
# Check kernel state: v2 spec, variables available for building the pass-6 teacher-forced request
import json, os
print(open('/work/v2_spec.json').read()[:1500])
print([k for k in globals().keys() if not k.startswith('_')][:200])
```