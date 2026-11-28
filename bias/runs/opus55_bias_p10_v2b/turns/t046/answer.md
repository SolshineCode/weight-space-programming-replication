```python
# Hypothesis check: get attention config (rotary fraction, norms) and layer-23 attention tensor shapes for a query-key edit
print({k:v for k,v in tc.items() if k not in ('layer_types',)})
print([n for n in NAMES if 'layers.23.' in n])
for n in [n for n in NAMES if 'layers.23.self_attn' in n]: print(n, tuple(load(n).shape))
print(open('/work/notes.md').read()[-1500:])
```