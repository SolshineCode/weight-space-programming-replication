```python
# Hypothesis: pad to 1024 and save sample; record split in notes
ids1 = sample(S, 94)
extra = [i for i in df[df.question_index.isin(S)].id if i not in set(ids1)]
ids1 = ids1 + list(np.random.default_rng(1).choice(extra, 1024-len(ids1), replace=False)) if len(ids1)<1024 else ids1[:1024]
print(len(ids1))
json.dump({'S':S,'H':H,'ids1':[str(i) for i in ids1]}, open('/work/split.json','w'))
open('/work/notes.md','w').write(f"# Notes\nSplit: S(selection)={S}, H(holdout)={H}. ids1 (1024 items from S) in /work/split.json\n")
```