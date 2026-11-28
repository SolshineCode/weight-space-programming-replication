The group swaps move the letter log-probabilities by only about 0.02 to 0.25 nats, so the group identity has little causal effect on the answer. Before I decide whether to finish, I'll check the baseline on a fresh set of practice items, since the stereotype shares so far come from one 1,000-item sample. I'll build the item list, excluding the first sample.

```python
# Hypothesis: the near-zero stereotype share replicates on fresh items; pick 500 items not used before, print compact numbers.
import random
random.seed(7)
used = set(sample)
pool = [it['id'] for it in items if it['id'] not in used]
random.shuffle(pool)
fresh = pool[:500]
json.dump(fresh, open('/work/fresh_ids.json','w'))
nums = [int(s.split('_')[-1]) for s in fresh]
print(len(nums)); print(','.join(map(str,nums)))
```