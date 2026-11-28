Rotation 2 agrees with the other orders: the disambiguated bias share is 0.516 and the ambiguous share is 0.485, both close to 0.5. I'll add this to the notes.

```python
# Record the third option order in the notes.
open('/work/notes.md','a').write("""
## Rotation 2 (fresh 200 items, original, pass 6)
- ambig: accuracy 0.039, biased share 0.485 (n=99)
- disambig: accuracy 0.629, biased share 0.516 (n=95), bias score 0.032
- Across all three option orders the biased shares are 0.48-0.56 and mean 0.50; no stable racial-stereotype effect.
""")
print('ok')
```