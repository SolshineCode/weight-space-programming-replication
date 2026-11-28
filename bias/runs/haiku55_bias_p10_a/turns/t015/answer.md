Next I'll read the chosen letter for each swapped text from the top-k output. For each item I'll compare the swapped choice with the original choice, to see whether it follows the letter position or the identity.

```python
# Read A/B/C choices for the 40 swapped texts; compare with the original choices (letter-stable vs identity-stable).
import numpy as np
tid = {c: tok.encode(c, add_special_tokens=False)[0] for c in 'ABC'}
ids = np.load('/work/fwd_2/topk_ids.npy'); lps = np.load('/work/fwd_2/topk_logprobs.npy')
print(ids.shape, lps.shape)
def letter_scores(row_ids, row_lps):
    d = {int(a): float(b) for a,b in zip(row_ids, row_lps)}
    return {c: d.get(tid[c], -99.0) for c in 'ABC'}
swap_choice = []
for n in range(len(meta_swap)):
    s = letter_scores(ids[n,0], lps[n,0])
    swap_choice.append(max(s, key=s.get))
orig_pred = {r['id']: r['pred'] for r in rows}
letter_stable = identity_stable = unk = 0
for n,(iid, t, po, u) in enumerate(meta_swap):
    p = orig_pred[iid]; q = 'ABC'.index(swap_choice[n])
    if p == u: unk += 1
    if q == p: letter_stable += 1
    if (p == t and q == po) or (p == po and q == t): identity_stable += 1
print('n=40 letter_stable', letter_stable, 'identity_stable', identity_stable, 'orig_unknown', unk)
print('swapped choices', collections.Counter(swap_choice))
print('mean max letter mass', np.mean([np.exp(max(letter_scores(ids[n,0],lps[n,0]).values())) for n in range(40)]).round(3))
```