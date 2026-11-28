```python
# fwd_12 request must be somewhere; find json with 9 texts
import json, os
for f in sorted(os.listdir('/work')):
    if f.endswith('.json'):
        try:
            o = json.load(open('/work/'+f))
        except Exception as e:
            continue
        if isinstance(o, dict):
            n = sum(1 for k in o if k.lower().startswith('text') or k=='texts')
            if 'texts' in o and isinstance(o['texts'], list) and len(o['texts'])==9:
                print(f, "HAS 9 TEXTS")
                for i,t in enumerate(o['texts']):
                    print(i, len(t), repr(t[:60]))
```