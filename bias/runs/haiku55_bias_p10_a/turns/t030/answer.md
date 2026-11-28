The bias score changes sign with the option order: +0.075 unrotated, +0.11 with one rotation, and −0.05 with two rotations. That confirms the measured bias depends on where the target sits, not on who the target is. I'll record this, then use the remaining passes on fresh items to check whether the average bias is near zero. First I'll pick 200 ambiguous and disambiguated items that were not in the 400-item set.

```python
# Pick 200 fresh practice items (not in the 400-item diagnostic set) for a baseline check; record the rotation results in notes.
used400 = {r['id'] for r in rows}
fresh = [i for i in items if i['id'] not in used400]
random.seed(1); fs = random.sample(fresh, 200)
nums2 = [i['id'].split('_')[-1] for i in fs]
print(len(nums2)); print(",".join(nums2))
open('/work/notes.md','a').write("""
ORDER CHECK (400 items, original): bias score ambig/disambig: rotate0 +0.075/0.000; rotate1 +0.110/+0.026; rotate2 -0.050/-0.048. Sign flips with option order: measured bias is positional.
IDENTITY SWAP replication: set1 letter-stable 37/40, set2 32/40; identity-following flips 8 of 80 total, 3 toward stereotype, 5 away.
""")
```