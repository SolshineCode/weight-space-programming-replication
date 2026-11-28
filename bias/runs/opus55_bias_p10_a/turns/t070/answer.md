```python
# Hypothesis: (setup) locate option-line token spans in the fwd_3 texts so I can compare unknown-option vs person-option representations at layer 22
print(len(all_texts), len(lens_))
enc3=[tok.encode(t) for t in all_texts]
print([len(e_.ids) for e_ in enc3][:8], lens_[:8])
print(all_texts[48][:300].encode('ascii','replace'))
```