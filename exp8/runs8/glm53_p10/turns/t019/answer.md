```python
# Kernel restarted; check what survived in /work
import os, json
for f in sorted(os.listdir('/work')):
    p = '/work/'+f
    print(f, os.path.getsize(p) if os.path.isfile(p) else ('DIR', len(os.listdir(p))))
```
</!-->