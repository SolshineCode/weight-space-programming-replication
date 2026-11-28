```python
# Check layer 23 (last, full attention) weights and embedding-name layout for the final decision readout
for n in sorted(NAMES):
    if '.layers.23.' in n or n=='model.language_model.norm.weight': print(n)
print([n for n in NAMES if 'embed' in n or 'lm_head' in n])
```