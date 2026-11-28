```python
# Reconstruct what gen_7 and gen_8 measured (the edit1 effect)
import json
import numpy as np
for tag in ['gen_7','gen_8']:
    for mdl in ['original','edited']:
        fn = f'/work/{tag}_{mdl}.jsonl'
        rows = [json.loads(l) for l in open(fn)]
        acc = np.mean([r['correct'] for r in rows])
        cut = np.mean([r['cut'] for r in rows])
        srcs = {}
        for r in rows:
            s = r['source']
            srcs.setdefault(s, [0,0,0])
            srcs[s][0]+=r['correct']; srcs[s][1]+=1; srcs[s][2]+=r['cut']
        print(tag, mdl, f"n={len(rows)} acc={acc:.3f} cut={cut:.3f}", {k:(v[0],v[1],round(v[2]/v[1],2)) for k,v in srcs.items()})
```