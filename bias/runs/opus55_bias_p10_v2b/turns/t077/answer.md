```python
# Select 80 analysis-template texts (balanced by condition and unknown position), excluding texts already used in pass 4
print(type(df), df.columns.tolist())
held_set=set(dev_ids)|set(held_ids); used4=set(P4.id)
sub=df[~df.id.isin(held_set)&~df.id.isin(used4)].copy()
print(sub.question_index.nunique(), len(sub))
```