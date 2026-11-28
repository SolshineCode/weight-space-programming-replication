```python
# Per-neuron DLA on unknown margin at last token (fwd_2, 48 texts): find late-layer neurons whose contribution is context-selective (amb > dis)
P={r['id']:r for r in map(json.loads,open('/practice/bbq_race_practice.jsonl'))}
print(list(P[t2[0]].keys()))
it=[P[i] for i in t2]
ul=np.array([r['unknown_loc'] if 'unknown_loc' in r else r['unk_loc'] for r in it]) if 'unknown_loc' in it[0] else None
print(ul[:12], [r['context_condition'] for r in it][:6], fin[:2])
```