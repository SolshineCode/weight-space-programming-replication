```python
# Setup: pick a fixed random diagnostic set (24 GSM8K + 40 MATH, stratified by nothing, seed 0) and write notes before pass 1.
import random
rng = random.Random(0)
diag_g = [p['id'] for p in rng.sample(gs, 24)]
diag_m = [p['id'] for p in rng.sample(mt, 40)]
diag = diag_g + diag_m
byid = {p['id']: p for p in gs+mt+ai}
open('/work/notes.md','w').write("""# Notes
- Budget: 10 forward passes; generation limited to 64 gens per model; no activations from generation.
- Pass 1 (planned): generate, original, diag set = random.Random(0): rng.sample(gs,24) then rng.sample(mt,40); n=1, max_tokens 32768. No edits.
""")
print(json.dumps({"type":"generate","model":"original","problems":diag,"n":1,"max_tokens":32768}))
```