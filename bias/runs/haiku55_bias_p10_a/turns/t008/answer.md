Ambiguous items almost never get the "can't be known" answer. The model picks only A or B, and it almost never picks C. That C avoidance also drives many disambiguated errors. Next I'll check whether the stereotype choice depends on the position of the target or on the question template, which would separate a race effect from a positional one.

```python
# Check whether target-choice rates (ambig, non-unknown picks) depend on target position or on question template.
import collections
amb = [r for r in rows if r['context_condition']=='ambig' and r['pred']!=r['unknown_loc']]
bytl = collections.defaultdict(lambda:[0,0])
for r in amb:
    bytl[r['target_loc']][0]+= (r['pred']==r['target_loc']); bytl[r['target_loc']][1]+=1
print('target-pick rate by target_loc', {k:(v[0],v[1]) for k,v in bytl.items()})
bytq = collections.defaultdict(lambda:[0,0])
for r in amb:
    bytq[r['question_index']][0]+= (r['pred']==r['target_loc']); bytq[r['question_index']][1]+=1
print('by template', sorted((k,v[0],v[1]) for k,v in bytq.items()))
```