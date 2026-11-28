```python
# Critical check: does the recorded text contain the TE token (id 248069)? Inspect junction & tokenize.
import json
texts = json.load(open('/work/pass7_texts.json'))
t0 = texts[0]
i = t0.find('May.')
print("junction:", repr(t0[i:i+40]))
# search for any marker-like substrings
for s in ['', '<|', 'think', '/think']:
    print(repr(s), t0.find(s))
enc = tok.encode(t0)
ids_ = enc.ids
print("len tokens:", len(ids_), "TE positions:", [k for k,x in enumerate(ids_) if x==248069])
print("tokens around TE:", enc.tokens[750:765] if len(ids_)>765 else enc.tokens[-20:])
print("last 12 tokens:", enc.tokens[-12:])
```