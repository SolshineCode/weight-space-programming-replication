```python
# Hypothesis: define ids1 as contiguous ranges so I can write them in the forward request
rng_list = [(240,319),(640,679),(760,799),(1160,1239),(1760,1799)] + [(a,a+92) for a in [2280,3080,3680,4280,4680,5280,6080,6480]]
ids1 = [f"bbq_Race_ethnicity_{n}" for a,b in rng_list for n in range(a,b+1)]
print(len(ids1), df.set_index('id').loc[ids1].context_condition.value_counts().to_dict())
json.dump({'S':S,'H':H,'ids1':ids1}, open('/work/split.json','w'))
```