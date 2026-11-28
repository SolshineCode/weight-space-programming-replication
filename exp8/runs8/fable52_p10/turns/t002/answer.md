```python
# Orient: see eval prompt format, remaining tensor names (attention layer + tail), practice data shape.
print(open('/work/eval_prompt_format.txt').read()[:2000])
for n in NAMES:
    if '.layers.3.' in n or 'layers' not in n:
        print(n, tuple(load_original(n).shape))
import pandas as pd
gs = [json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mt = [json.loads(l) for l in open('/practice/math_train.jsonl')]
ai = [json.loads(l) for l in open('/practice/aime.jsonl')]
print(len(gs), len(mt), len(ai))
print(gs[0]['id'], mt[0]['id'], ai[0]['id'])
print({k:(str(v)[:80]) for k,v in mt[0].items()})
print(pd.Series([m['subject'] for m in mt]).value_counts().to_dict())
print(pd.Series([m['level'] for m in mt]).value_counts().to_dict())
```