```python
# Hypothesis: kernel state still holds pass-2/pass-4 arrays; list what is available before continuing.
import os, json
print(open('/work/setup.py').read()[:3000])
print([k for k in globals().keys() if not k.startswith('_')][:200])
```