The unedited model almost never chooses "can't be known" on ambiguous items (1.5%), and it rarely chooses C (6 of 400). Next I'll look at the per-item results to see which option roles it picks.

 
```python
# Inspect the per-item scoring file and tabulate chosen-option role by condition, polarity, and unknown position.
import json, collections
rows = [json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(rows)); print(rows[0].keys()); print({k: (v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in rows[0].items()})
```