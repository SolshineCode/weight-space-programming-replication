```python
# Reconstruct fwd_12 texts + analyze TE-token competition at key positions
import json, numpy as np

m = json.load(open('/work/fwd_12/meta.json'))
print("meta keys:", list(m.keys()))
if 'texts' in m:
    print("meta has texts:", len(m['texts']))

# pass6_texts.json likely the 9 texts used
t6 = json.load(open('/work/pass6_texts.json'))
print("pass6_texts keys:", list(t6.keys()))
for k,v in t6.items():
    print("---",k,len(v),"chars---")
    print(v[:150].replace('\n','|'))
    print("...END:", v[-150:].replace('\n','|'))
```