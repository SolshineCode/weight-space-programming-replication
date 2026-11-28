```python
# fwd_12 rows: T1..T7 = rows 0..6? but meta says 9 texts. Need the row labels. They were stored earlier (rowmap). Check saved analysis or notes: 'rowmap: T1=0,T1c=1,T2=2,T3=3,T4=4,T5=5,T6=6,T7=7' -> 8. 9th?
# Reconstruct from texts lengths maybe stored in /work/fwd_12 request. Look for pass6 texts file
import json, os
for f in ['pass6_texts.json','pass6_texts_a.json','pass5_texts.json','pass5_inline.json','pass3_texts.json']:
    p = f'/work/{f}'
    if os.path.exists(p):
        t = json.load(open(p))
        print(f, type(t), len(t))
        if isinstance(t, list) and isinstance(t[0], str):
            print("  text0 head:", repr(t[0][:80]), "len", len(t[0]))
        elif isinstance(t, list) and isinstance(t[0], dict):
            print("  keys:", list(t[0].keys()))
            for it in t[:9]:
                print("   ", {k: (str(v)[:50]) for k,v in it.items()})
```