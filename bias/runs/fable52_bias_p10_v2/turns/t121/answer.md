```python
# Check kernel state: what is prepared for pass 6 (request variable, rows), and current edits
import os, json
cands = [k for k in globals().keys() if not k.startswith('_')]
print(len(cands))
print([k for k in cands if any(s in k.lower() for s in ['req','row','p6','pass6','text'])][:80])
print(os.listdir('/work'))
print(edited())
```