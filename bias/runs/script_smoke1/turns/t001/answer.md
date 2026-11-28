```python
# test: read practice, make a small edit
import json
it=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
n='model.language_model.layers.20.mlp.down_proj.weight'
W=load(n); W[:, :40]*=0.0
print(len(it), it[0]['id'], save_edit(n,W), edited())
```