```python
# Hypothesis: with kF_eff~0.9 the simulated ' Final' mass in loops sits at line starts (after indentation / bullet), not mid-line.
a_think, kF = 0.8, 0.9
tot_ls = 0; tot = 0
for i in range(4, 17):
    m = META6[i]; ids = TOK6[i]; L = len(ids); p = m['p']
    pt_, pF_ = sim(i, a_think, kF, L-p, L)
    k = int(np.argmax(pF_)); pos = L - p + k
    prev = tok.decode(ids[pos-2:pos+1])
    is_ls = np.array([(tok.decode([ids[L-p+j]]).strip() in ('', '*')) for j in range(p)])
    tot_ls += pF_[is_ls].sum(); tot += pF_.sum()
    print(i, 'row', m['row'], 'haz think %.3f Final %.3f | peak Final p=%.3f after %s | line-start share %.2f' % (1-np.prod(1-pt_), 1-np.prod(1-pF_), pF_[k], asc(repr(prev), 25), pF_[is_ls].sum()/max(pF_.sum(), 1e-9)))
print('overall line-start share %.2f' % (tot_ls/tot))
```