```python
# The IND token 262 is a SINGLE token '   ' (3 spaces)?? Actually '   ' - 3 spaces. Check exact whitespace patterns around loop "paragraph" starts
import json, numpy as np
texts=json.load(open('/work/pass6_texts.json'))
for k in ['T4','T5','T8','T9']:
    t=texts[k]
    i=t.find('Wait')
    print(f"== {k} around 'Wait':", repr(t[max(0,i-60):i+40]))
    print()
```