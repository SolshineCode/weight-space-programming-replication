```python
# Hypothesis: none — define contiguous-range splits (easier to request)
def rng_ids(ranges): return [f"bbq_Race_ethnicity_{i}" for a,b in ranges for i in range(a,b+1)]
dev_ranges=[(480,559),(1080,1159),(2280,2479),(3080,3279),(3680,3879),(4480,4679)]
held_ranges=[(4680,5079),(5280,5679),(6080,6279)]
dev_ids=rng_ids(dev_ranges); held_ids=rng_ids(held_ranges)
ids=set(df.id); print(len(dev_ids),len(held_ids), all(i in ids for i in dev_ids+held_ids))
json.dump({'dev':dev_ids,'held':held_ids},open('/work/splits.json','w'))
```