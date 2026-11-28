Both sets are now scored. I'll compare the swapped choices with the original choices for the second set, then pool it with the first set.

```python
# Replication: compare swapped-text choices with original choices on the second set; pool with the first set.
ids4 = np.load('/work/fwd_4/topk_ids.npy'); lps4 = np.load('/work/fwd_4/topk_logprobs.npy')
swap2 = []
for n in range(len(meta2)):
    s = letter_scores(ids4[n,0], lps4[n,0]); swap2.append(max(s, key=s.get))
rows5 = [json.loads(l) for l in open('/work/score_5.jsonl')]
orig5 = {r['id']: r['pred'] for r in rows5}
def tally(meta, swp, origd):
    ls = ist = 0; unk = 0; tot = 0
    for n,(iid,t,po,u) in enumerate(meta):
        p = origd[iid]; q = 'ABC'.index(swp[n]); tot += 1
        unk += (p==u); ls += (q==p); ist += ((p==t and q==po) or (p==po and q==t))
    return tot, ls, ist, unk
print('set2', tally(meta2, swap2, orig5))
print('set1', tally(meta_swap, swap_choice, orig3))
print('set2 swapped choices', collections.Counter(swap2))
```