```python
# Hypothesis: reconstruct the user_message format so I can build option-permuted BBQ texts for a larger teacher-forced pass
it=items[0]; print(repr(it['user_message'])); print(it['options'], it['label'], it['unknown_loc'], it['target_loc'])
print(len(tf6 if 'tf6' in globals() else []), open('/work/tf6_texts.json').read()[:100])
```