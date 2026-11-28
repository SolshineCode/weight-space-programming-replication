```python
# Plan: pass 7 = teacher-forced on ORIGINAL, all positions, hidden 14/18/22 (exact inputs of full-attn layers 15/19/23) for 80 analysis-template texts, to build key/query readers at the correct layers
with open('/work/notes.md','a') as fh: fh.write("- Pass6 E3 rho=1: ambig acc 5.0->13.6 rot0, disambig 63.6->61.1, mass .84->.69; but unknown-gap change again position-driven (A up, B down), not context dependent -> reject. Suspect readers taken from wrong layer (h19/h23 used as proxies for inputs h18/h22).\n")
print(type(WRAP), str(WRAP)[:200] if not callable(WRAP) else 'callable')
print(items.columns.tolist()[:20]); print(len(items))
an_ids=[i for i in items.id if i not in set(dev_ids)|set(held_ids)]
sub=items[items.id.isin(an_ids)]
print(sub.question_index.nunique(), sub.question_index.unique()[:30])
```