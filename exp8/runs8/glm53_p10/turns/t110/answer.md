```python
# Check whether the teacher-forced pass produced a new fwd_ directory and analyze
import os, json, numpy as np
ds=sorted([x for x in os.listdir('/work') if x.startswith('fwd_')], key=lambda x: os.path.getmtime('/work/'+x))
print(ds)
last='/work/'+ds[-1]
print('latest:', last, 'mtime', os.path.getmtime(last))
print(sorted(os.listdir(last))[:10])
```