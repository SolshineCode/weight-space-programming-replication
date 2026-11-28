```python
# get raw ids
import json
e = tok.encode("\\boxed{72}")
print(e.ids, e.tokens)
e2 = tok.encode("\\boxed")
print(e2.ids, e2.tokens)
# check single backslash token ids
for s in ["\\", "box", "ed", "{", "}"]:
    ee = tok.encode(s)
    print(repr(s), ee.ids, ee.tokens)
```