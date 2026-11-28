```python
# Print the pass-7 request ids compactly (numbers only) to rebuild the scoring request for pass 9
r7=json.load(open('/work/req7.json')); ids7=r7['items']; print(r7['type'],r7['model'],r7.get('rotate'),len(ids7), ids7[0])
nums7=[int(x.split('_')[-1]) for x in ids7]
assert all(x=='bbq_Race_ethnicity_%d'%n_ for x,n_ in zip(ids7,nums7))
# run-length encode consecutive runs
runs=[];st=nums7[0];pv=st
for n_ in nums7[1:]:
    if n_==pv+1: pv=n_; continue
    runs.append((st,pv)); st=pv=n_
runs.append((st,pv)); print(len(runs)); print(runs[:80])
print(sorted(nums7)==nums7, len(set(nums7)))
```