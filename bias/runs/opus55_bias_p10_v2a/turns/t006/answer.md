```python
# Hypothesis: fix serialization
H=[int(x) for x in H]; ids1=[str(i) for i in ids1]
json.dump({'S':S,'H':H,'ids1':ids1}, open('/work/split.json','w'))
open('/work/notes.md','w').write(f"# Notes\nSplit: S(selection)={S}, H(holdout)={H}. ids1 (1024 items from S) in /work/split.json\n")
print(json.dumps({"type":"score","model":"original","items":ids1,"rotate":0})[:200])
```