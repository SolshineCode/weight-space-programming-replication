```python
# Template overlap: which BBQ templates (q) were used in fits (passes 2,4) vs pass-6 'new' pairs; and list practice-data variable for held-out planning
q6=Counter(str(r['q']) for r in rows6f if r['kind'] in('A','D')); qfit=Counter(q_all[np.isin(kind_all,['A','D','F'])])
print('fit templates',sorted(qfit.items())); print('pass6 templates',sorted(q6.items()))
print([k for k in cands if any(s in k.lower() for s in ['prac','items','df','bbq'])][:40])
```