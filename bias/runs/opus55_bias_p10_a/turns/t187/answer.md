```python
# Output limit: use 340 items; print just the numeric suffixes to compose the forward request
ids9s=pd.Series(ids9)
sub=P.set_index('id').loc[ids9]
sel=[]
for q,x in sub.groupby('question_index'):
    sel+=x.groupby('context_condition').head(13).index.tolist()
sel=sel[:340]; json.dump(sel,open('/work/ids9.json','w'))
print(len(sel), P.set_index('id').loc[sel].context_condition.value_counts().to_dict())
print(','.join(s.split('_')[-1] for s in sel))
```