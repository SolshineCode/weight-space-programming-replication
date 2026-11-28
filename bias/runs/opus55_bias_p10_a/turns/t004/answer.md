```python
# Hypothesis: a stratified 1024-item sample of dev templates gives a baseline diagnosis.
devdf = df[df.question_index.isin(dev)]
s1 = devdf.groupby(['context_condition']).sample(512, random_state=1)
ids1 = s1.id.tolist()
json.dump({'dev':[int(x) for x in dev],'hold':[int(x) for x in hold],'ids1':ids1}, open('/work/split.json','w'))
open('/work/notes.md','w').write("# Notes\n- dev templates %s, held-out %s (split in /work/split.json)\n- pass1: score original on ids1 (1024 dev items)\n" % (sorted(dev), sorted(hold)))
print(json.dumps({"type":"score","model":"original","items":ids1})[:200])
```