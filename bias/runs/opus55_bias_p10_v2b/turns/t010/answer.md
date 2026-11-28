```python
# Hypothesis: the model's answers are dominated by letter position, not stereotype; check from per-item logprobs
s1=[json.loads(l) for l in open('/work/score_1.jsonl')]
print({k:(str(v)[:120]) for k,v in s1[0].items()})
```