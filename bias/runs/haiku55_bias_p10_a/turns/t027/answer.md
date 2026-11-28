The pooled numbers are 69 of 80 letter-stable and 9 of 80 identity-stable, where the identity-stable cases are the flips between the two persons. I'll check the direction of those flips: whether identity-driven changes move toward the stereotyped group or away from it.

```python
# Direction of identity-driven flips: did items where the choice followed identity move toward the stereotyped target?
def flips(meta, swp, origd):
    out = []
    for n,(iid,t,po,u) in enumerate(meta):
        p = origd[iid]; q = 'ABC'.index(swp[n])
        if p != u and q != u and q != p and q != 2:
            out.append((iid, 'orig_target' if p==t else 'orig_other', 'swap_pick_target' if q==po else 'swap_pick_other'))
    return out
f1 = flips(meta_swap, swap_choice, orig3); f2 = flips(meta2, swap2, orig5)
print(f1); print(f2)
print(collections.Counter((a,b) for _,a,b in f1+f2))
```