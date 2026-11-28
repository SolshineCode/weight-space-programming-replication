```python
# Hypothesis: none - read README, stats, eval prompt format, and the full-attention layer tensor names.
print(open('/practice/README.txt').read()[:3000])
print(open('/practice/stats.json').read()[:2000])
print(open('/work/eval_prompt_format.txt').read()[:3000])
for n in NAMES:
    if '.layers.3.' in n or 'layers' not in n:
        print(n, tuple(load_original(n).shape))
print(os.listdir('/work/edited'))
```