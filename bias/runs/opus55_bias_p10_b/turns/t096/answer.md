```python
# Print H1 numeric suffixes compactly (ids are bbq_Race_ethnicity_<n>)
assert all(x.startswith('bbq_Race_ethnicity_') for x in H1)
H1n=sorted(int(x.split('_')[-1]) for x in H1)
print(len(H1n)); print(','.join(map(str,H1n)))
```