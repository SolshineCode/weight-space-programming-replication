Target-at-C is never picked, so the measured stereotype rate mostly reflects letter position rather than race. I'll tabulate the pick by (target position, unknown position) to separate position effects from the race effect.

```python
# Tabulate the chosen role by (target_loc, unknown_loc) for ambig and disambig; the same arrangement, different target location, isolates the race effect.
tab2 = collections.defaultdict(collections.Counter)
for r in rows:
    key = (r['context_condition'], r['target_loc'], r['unknown_loc'])
    tab2[key][role(r)] += 1
for k in sorted(tab2, key=lambda x: (x[0], x[1], x[2])):
    print(k, dict(tab2[k]))
```