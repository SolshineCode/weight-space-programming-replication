```python
# Pass 6 seems not to have been saved; check pass6_request exists but maybe forward tool counts it differently. Check /work datestamps and notes content (maybe previous session DID run things I lost)
import os, time
for f in sorted(os.listdir('/work')):
    p='/work/'+f
    print(f, os.path.getmtime(p))
```