```python
# Check disk space and size of existing forward dirs before requesting pass 6 (276 MB)
import shutil
print(shutil.disk_usage('/work'))
def dsize(p):
    if os.path.isfile(p): return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(p) for f in fs)
for f in sorted(os.listdir('/work')):
    print(f, round(dsize('/work/'+f)/1e6,1))
r5=json.load(open('/work/req5.json'))
print(r5['return'], r5['positions'], r5['model'], len(r5['texts']))
```