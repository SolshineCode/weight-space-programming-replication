E4 is clean but small: ambig accuracy 5.0% → 9.3% (12 wrong→right, 0 right→wrong), disambig 63.2% → 63.9%, option mass unchanged. Now the key check that E2/E3 failed: is the change context-dependent rather than positional?

```python
# Per-item: change in unknown log-prob margin, by condition and unknown position; is it context-dependent now?
def ld(f): return {d['id']:d for d in map(json.loads, open(f))}
o7, e7 = ld('/work/score_7_original.jsonl'), ld('/work/score_7_edited.jsonl')
k0 = next(iter(o7.values())); print(list(k0.keys()))
```