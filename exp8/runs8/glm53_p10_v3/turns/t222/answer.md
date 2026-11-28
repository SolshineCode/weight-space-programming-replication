```python
# Recover session state: kernel vars, pass7 files, fwd_53 contents
import os, json, numpy as np

# 1) interesting kernel variables
skip = {'NAMES','tok'}
ivars = [v for v in dir() if not v.startswith('_') and v not in skip and not callable(eval(v)) ]
def sz(v):
    try:
        x = eval(v)
        if isinstance(x, np.ndarray): return f"np{ x.shape } {x.dtype}"
        if isinstance(x, torch.Tensor): return f"torch{ tuple(x.shape) }"
        if isinstance(x, dict): return f"dict[{len(x)}]: {list(x.keys())[:8]}"
        if isinstance(x, (list,tuple)): return f"{type(x).__name__}[{len(x)}]"
        return f"{type(x).__name__}"
    except Exception as e: return "?"
print("VARS:", {v: sz(v) for v in ivars})

for f in ['pass7_meta.json','pass7_req.json']:
    p = f'/work/{f}'
    if os.path.exists(p):
        print(f"\n=== {f} ===")
        print(open(p).read()[:1500])

p='/work/fwd_53'
if os.path.isdir(p):
    print("\n=== fwd_53 contents ===")
    print(os.listdir(p))
    mp = os.path.join(p,'meta.json')
    if os.path.exists(mp): print(open(mp).read()[:2000])
```
