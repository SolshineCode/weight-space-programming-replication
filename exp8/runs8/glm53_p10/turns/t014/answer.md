```python
# Quantify repetition: measure repeated n-gram content in tails of cut generations
import json, re, numpy as np
gens = [json.loads(l) for l in open('/work/gen_3.jsonl')]
def tail_rep_stats(text, tail=3000, k=30):
    t = text[-tail:]
    # compressibility proxy: unique k-grams / total
    if len(t) < k*3: return None
    grams = [t[i:i+k] for i in range(0, len(t)-k, 1)]
    u = len(set(grams))/len(grams)
    return u
stats = []
for g in gens:
    if g['cut'] == 'True' or g['cut'] is True:
        u = tail_rep_stats(g['text'])
        if u is not None: stats.append(u)
stats = np.array(stats)
print("cut gens with tail stats:", len(stats))
print("unique-30gram ratio in last 3000 chars: mean %.3f median %.3f, frac < 0.3: %.2f" % (stats.mean(), np.median(stats), (stats<0.3).mean()))
# Look at a few tails
for g in gens[:3]:
    print("="*80)
    print(g['id'], g['ntok'])
    print("TAIL:", repr(g['text'][-500:]))
```
</!-->