```python
# Which 560 dev items did pass 5/6 use? (to reuse the same set)
ids6 = [json.loads(l)['id'] for l in open('/work/score_6_original.jsonl')]
print(len(ids6), ranges(ids6))
```