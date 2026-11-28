```python
# Hypothesis: inspect layer-23 attention tensor shapes / config to plan a head-level analysis.
print(open('/model/config.json').read()[:3000])
print([n for n in NAMES if 'layers.23.' in n])
```