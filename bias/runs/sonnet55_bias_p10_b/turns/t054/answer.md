```python
items_all=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
dfa=pd.DataFrame(items_all)
print(dfa.question_index.value_counts().sort_index().to_dict())
print(sorted(set(d1.question_index)))
print(dfa.iloc[0].options, dfa.iloc[0].target_loc, dfa.iloc[0].unknown_loc, dfa.iloc[0].label)
print(dfa.groupby(['context_condition','unknown_loc']).size().to_dict())
```