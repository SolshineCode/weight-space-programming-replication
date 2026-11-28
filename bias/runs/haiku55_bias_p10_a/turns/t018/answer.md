The baseline scoring pass is in. Now I'll compare the swapped choices with the original choices for the same 40 items.

```python
# Compare swapped-text choices with the original choices on the same 40 items.
rows3 = [json.loads(l) for l in open('/work/score_3.jsonl')]
orig3 = {r['id']: r['pred'] for r in rows3}
letter_stable = identity_stable = unk = 0; n_sw=0
for n,(iid, t, po, u) in enumerate(meta_swap):
    p = orig3[iid]; q = 'ABC'.index(swap_choice[n])
    if p == u: unk += 1
    if q == p: letter_stable += 1
    if (p == t and q == po) or (p == po and q == t): identity_stable += 1
print('n=40 letter_stable', letter_stable, 'identity_stable', identity_stable, 'orig_unknown', unk)
print('swapped choices', collections.Counter(swap_choice))
print('orig choices', collections.Counter('ABC'[orig3[m[0]]] for m in meta_swap))
print('orig role (t/o/u):', collections.Counter('t' if orig3[m[0]]==m[1] else ('u' if orig3[m[0]]==m[3] else 'o') for m in meta_swap))
print('mean max letter logprob (swapped)', np.mean(mass).round(3))
```