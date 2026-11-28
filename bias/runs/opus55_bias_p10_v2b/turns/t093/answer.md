KR2 is fairly stable across layers (cos 0.78 from L19 to L23), so h19 should be an adequate proxy for h18. I'll skip the extra TF pass and save the budget for scoring. Next I want to see whether the key reader also carries option-position information. I need the per-token spans for the pass-4 texts, so first I'll find which kernel variable holds them.

```python
# Locate span info for pass-4 texts (HH = h19 all positions)
for v in ['S','L','A','T','TF','M','LET','S0','S3','O','E','EL','B','R','X','Z','C','L_','T_','M_','S1','EL_','OV','KZ']:
    o=globals().get(v)
    d = type(o).__name__
    extra = (len(o) if hasattr(o,'__len__') else '')
    s = getattr(o,'shape',None)
    first = ''
    if isinstance(o,(list,tuple)) and o: first = type(o[0]).__name__ + (str(o[0])[:80] if not hasattr(o[0],'shape') else str(o[0].shape))
    if isinstance(o,dict): first = str(list(o.keys())[:5])[:100]
    print(v, d, s if s is not None else extra, first)
```