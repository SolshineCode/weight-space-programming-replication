```python
# Look at the tail of a cut gen text to confirm where "" should appear and chat framing
import json
g = [json.loads(l) for l in open('/work/gen_2.jsonl')]
t = g[0]['text']
print(repr(t[-400:]))
print("---HEAD---")
print(repr(t[:200]))
```