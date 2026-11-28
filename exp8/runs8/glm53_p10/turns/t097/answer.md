```python
# Inspect attention weight shapes to plan head-level analysis (names contain layer indices)
import re
attn_names=[n for n in NAMES if 'self_attn' in n and ('layers.3.' in n or 'layers.7.' in n)]
for n in sorted(attn_names): print(n)
```