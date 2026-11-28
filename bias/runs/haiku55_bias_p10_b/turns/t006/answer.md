Baseline numbers: the model almost never picks "can't answer" on ambiguous items (4.2%), and it rarely outputs the letter C at all (35 of 1,000). I'll break the errors down by option position and by stereotype.

```python
# Hypothesis: the unknown-option failure is tied to letter position (C is rarely produced), not only to the stereotype.
import json, collections
rows = [json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(rows), list(rows[0].keys()))
print(json.dumps(rows[0])[:600])
```