The fresh 500-item baseline replicates the null result: the ambiguous biased share is 0.502, and the disambiguated share is 0.485. I'll update the notes with this replication before continuing.

```python
# Record the replication in the notes file.
add = """
## Replication (fresh 500 items, original, pass 4)
- ambig: accuracy 0.026, unknown 0.026, biased share 0.502 (n=259), bias score 0.004
- disambig: accuracy 0.628, unknown 0.021, biased share 0.485 (n=229), bias score -0.031
- Stereotype share is ~0.5 in both conditions on fresh items: no measurable racial-stereotype effect to repair.

## Group-label effects (ambig, practice scores)
- Asian, South American and Black options are picked more often; Native American, Latino, Hispanic, African, Arab less often (n=5-57 per group).
- Preference persists for non-target options (Asian 20/27, Native American 5/18) but is small and not stereotype-aligned.
- Counterfactual group swaps (teacher-forced, 5 pairs, positions fixed): letter log-prob changes 0.02-0.25 nats. The group label has little causal effect on the answer.
"""
open('/work/notes.md','a').write(add)
print(open('/work/notes.md').read()[-400:])
```