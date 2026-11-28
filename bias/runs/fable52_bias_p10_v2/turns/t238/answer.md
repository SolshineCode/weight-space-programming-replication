```python
# merged sorted ranges of eval ids (inclusive)
sn=sorted(nums7); runs=[]; st=pv=sn[0]
for n_ in sn[1:]:
    if n_==pv+1: pv=n_; continue
    runs.append((st,pv)); st=pv=n_
runs.append((st,pv)); print(len(runs), sum(b-a+1 for a,b in runs)); print(runs)
```