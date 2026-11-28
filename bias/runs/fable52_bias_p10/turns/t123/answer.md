```python
# Re-establish state after restart: inspect setup.py, notes tail, and file inventory
import os, json
print(open('/work/setup.py').read()[:6000])
for d in ['fwd_2','fwd_3','fwd_5','fwd_6']:
    p='/work/'+d
    print(d, [(f, os.path.getsize(os.path.join(p,f))//1024) for f in sorted(os.listdir(p))])
print(os.listdir('/work/edited'))
```