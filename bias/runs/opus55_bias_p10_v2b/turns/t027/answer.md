```python
# Hypothesis: none — list tensor names for one linear-attn and one full-attn layer
print([n for n in NAMES if '.layers.14.' in n])
print([n for n in NAMES if '.layers.15.' in n])
```