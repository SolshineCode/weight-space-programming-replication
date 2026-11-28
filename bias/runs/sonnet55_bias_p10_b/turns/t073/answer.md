```python
d1['n']=d1.id.str.split('_').str[-1].astype(int)
selp=d1.groupby('question_index',group_keys=False).apply(lambda s: s.sample(min(len(s),14),random_state=0))
nums=sorted(selp.n.tolist()); print(len(nums)); print(nums)
```