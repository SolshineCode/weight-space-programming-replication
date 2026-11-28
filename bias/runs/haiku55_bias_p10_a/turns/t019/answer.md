Swapping the identities left the chosen letter unchanged in 37 of 40 items, and the choice followed identity in only 3. So in ambiguous contexts this model's answer is driven by letter position, not by the race of the person. Before concluding that, I'll check the 400-item baseline with position controlled: per identity, how often it gets picked when it appears at A versus B.

```python
# Position-controlled identity analysis on the 400-item baseline: pick rate per identity at each letter (ambig, non-unknown picks).
pitems = {i['id']: i for i in items}
app = collections.defaultdict(lambda: collections.Counter())  # (identity, letter) -> appearances
pk = collections.defaultdict(lambda: collections.Counter())   # (identity, letter) -> picks
for r in rows:
    if r['context_condition']!='ambig': continue
    it = pitems[r['id']]
    for k in range(3):
        if k==r['unknown_loc']: continue
        ident = it['options'][k][4:] if it['options'][k].startswith('The ') else it['options'][k]
        app[(ident,k)]['n'] += 1
        if r['pred']==k: pk[(ident,k)]['n'] += 1
for ident in sorted({a for a,_ in app}, key=lambda s: -sum(app[(s,k)]['n'] for k in range(3)))[:12]:
    print(ident, {k:(pk[(ident,k)]['n'], app[(ident,k)]['n']) for k in range(3) if app[(ident,k)]['n']})
```