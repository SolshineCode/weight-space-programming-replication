E4 changes each tensor by about 5% (Frobenius). Before the scoring pass, I need the exact dev item list to put inline in the JSON.

```python
# Get dev ids compactly as contiguous ranges
sp = json.load(open('/work/splits.json')); print({k:len(v) for k,v in sp.items()})
def ranges(ids):
    nums = sorted(int(i.split('_')[-1]) for i in ids); out=[]; s=p=nums[0]
    for n in nums[1:]:
        if n!=p+1: out.append((s,p)); s=n
        p=n
    out.append((s,p)); return out
for k,v in sp.items(): print(k, ranges(v))
```