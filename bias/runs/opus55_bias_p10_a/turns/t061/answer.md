```python
# Hypothesis: identify output-projection tensor names of attention sublayers to edit writes along the ambiguity direction
print([n for n in NAMES if '.layers.13.' in n]); print([n for n in NAMES if '.layers.15.' in n])
```