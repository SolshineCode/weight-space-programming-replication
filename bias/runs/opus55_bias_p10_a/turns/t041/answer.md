```python
# Hypothesis: kernel state still holds my earlier analysis; inventory variables and files to reconstruct where I was
import os, json
g = {k: type(v).__name__ for k, v in globals().items() if not k.startswith('_') and type(v).__name__ not in ('module','function','type','builtin_function_or_method')}
print(g)
for d in ['fwd_2','fwd_3']:
    print(d, os.listdir('/work/'+d))
    m = json.load(open(f'/work/{d}/meta.json')); print({k:(v if len(str(v))<300 else str(v)[:300]) for k,v in m.items()})
print(open('/work/eval_prompt_format.txt').read()[:500])
```