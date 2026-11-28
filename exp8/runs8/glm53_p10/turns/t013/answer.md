```python
# Examine failure texts: look at tails of the 110 cut-off generations for repetition patterns
import json
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
print(len(gens), list(gens[0].keys()))
cut = [g for g in gens if g.get('failure')=='cut_at_max_tokens' or g.get('cut')]
print(len(cut))
import numpy as np
# check fields
print({k: (str(gens[0][k])[:80]) for k in gens[0]})
```
</!-->