I'm continuing with the remaining forward passes to test the null result on a second, independent set of identity-swapped items. This block builds 40 new swapped texts from ambiguous items not used before, and prints them along with their ids.

```python
# Build a second, independent set of 40 identity-swapped ambiguous items (not overlapping the first set) for replication.
used = {m[0] for m in meta_swap}
pool = [i for i in cand if i['id'] not in used]
sel2 = pool[1::max(1,len(pool)//40)][:40]
texts2 = []; meta2 = []
for i in sel2:
    msg, tl, p_o = build(i)
    texts2.append(W.format(msg)); meta2.append((i['id'], i['target_loc'], p_o, i['unknown_loc']))
print(len(texts2), sum(len(t) for t in texts2))
print(json.dumps(texts2[:20]))
print(json.dumps(texts2[20:]))
print([m[0].split('_')[-1] for m in meta2])
print(meta2)
```