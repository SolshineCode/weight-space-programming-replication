```python
# Look at user_message format and eval prompt format to build rotated texts
print(open('/work/eval_prompt_format.txt').read()[:600])
ex=P[t2[0]]; print(repr(ex['user_message'])); print(ex['options'], ex['label'], ex['unknown_loc'], ex['target_loc'])
sp=json.load(open('/work/split.json')); print(sp.keys() if isinstance(sp,dict) else sp[:3])
```