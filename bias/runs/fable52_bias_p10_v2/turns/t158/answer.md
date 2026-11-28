```python
# From diagnostic scoring pass 1 (original): disambig unknown-chosen share, accuracy, and unk margins; ambig stats
sc1=[json.loads(l) for l in open('/work/score_1.jsonl')]
print(len(sc1), sc1[0])
```