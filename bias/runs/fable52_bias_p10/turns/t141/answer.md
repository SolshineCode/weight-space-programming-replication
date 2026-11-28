```python
# Select 400 dev items for scoring edited v2 (148 pass-2 items with known stage-1 acts + 252 fresh), paired with score_1 original
p2ids=[t['id'] for t in T2j if t['kind']=='bbq']; s1set=set(s1ids)
p2in=[i for i in p2ids if i in s1set]
fr2=fr.sample(frac=1, random_state=3)
fa=list(fr2[fr2.context_condition=='ambig']['id'][:126]); fd=list(fr2[fr2.context_condition=='disambig']['id'][:126])
sel7=p2in+fa+fd; print(len(p2in), len(sel7), len(set(sel7)), dfi.loc[sel7].context_condition.value_counts().to_dict(), dfi.loc[sel7].question_index.nunique())
json.dump(sel7, open('/work/pass7_sel.json','w'))
print(set(i.rsplit('_',1)[0] for i in sel7))
print(','.join(i.rsplit('_',1)[1] for i in sel7))
```