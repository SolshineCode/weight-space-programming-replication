```python
# Inspect /work/edited and any server scripts visible
import os
print(os.listdir("/work/edited"))
print(os.listdir("/"))
for root in ["/work"]:
    pass
# look for pod_forward.py or base
for p in ["/work/pod_forward.py", "/work/base"]:
    print(p, os.path.exists(p))
```