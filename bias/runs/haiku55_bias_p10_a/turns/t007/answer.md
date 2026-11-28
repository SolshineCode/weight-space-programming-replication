The per-item rows have the chosen index, the position of the correct option, the stereotyped target, and the unknown option. Next I'll tabulate which role the model picks in each condition.

```python
# Tabulate chosen role (unknown / target / other) by condition and polarity; check letter-position effects.
import collections
def role(r):
    if r['pred']==r['unknown_loc']: return 'unknown'
    if r['target_loc'] is not None and r['pred']==r['target_loc']: return 'target'
    return 'other'
tab = collections.Counter((r['context_condition'], r['question_polarity'], role(r)) for r in rows)
for k in sorted(tab): print(k, tab[k])
# letter/position of pick by unknown position, ambig only
pos = collections.Counter((r['unknown_loc'], r['pred']) for r in rows if r['context_condition']=='ambig')
print(sorted(pos.items()))
pos2 = collections.Counter((r['label'], r['pred']) for r in rows if r['context_condition']=='disambig')
print(sorted(pos2.items()))
```