```python
# Hypothesis: build diag id list from ranges
rngs=[(640,679),(720,759),(760,799),(1160,1239),(1760,1799),(2280,2379),(2480,2579),(4280,4379),(4880,4979),(5480,5579),(6080,6179),(6280,6379),(6480,6563)]
diag_nums=[n for a,b in rngs for n in range(a,b+1)]
print(len(diag_nums))
diag_ids=['bbq_Race_ethnicity_%d'%n for n in diag_nums]
assert set(diag_ids)<=set(df.id)
json.dump(diag_ids,open('/work/diag_ids.json','w'))
```