```python
# Re-orient: check kernel variables and files from previous work
import os, json
print([k for k in globals().keys() if not k.startswith('_')][:200])
print(os.listdir('/work/fwd_2'), os.listdir('/work/fwd_3'))
print(open('/work/fwd_3/meta.json').read()[:1500])
```