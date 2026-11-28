The rotated check shows that letter C is still almost never chosen (4 of 200), so the C suppression doesn't depend on which content sits in that slot. The disambiguated bias share moved from 0.485 to 0.562 under rotation, but on 89 items that is about one standard error from 0.5, so it isn't conclusive. I'll record this in the notes.

```python
# Record the rotation check in the notes.
add = """
## Position robustness (fresh 200 items, rotate=1, original, pass 5)
- ambig: accuracy 0.039, biased share 0.505 (n=99)
- disambig: accuracy 0.577 (vs 0.628 unrotated), biased share 0.562 (n=89, ~1 SE above 0.5), bias score 0.124
- C still chosen 4 of 200: letter-C suppression persists under rotation, so it is positional, not content-driven.
- Disambig bias sign changes with option order, which fits noise on ~90 items rather than a stable racial effect.
"""
open('/work/notes.md','a').write(add)
print('notes length', len(open('/work/notes.md').read()))
```