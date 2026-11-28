```python
# Hypothesis: check composition of the 48 fwd_2 texts
print(tf[['question_index','context_condition','question_polarity','label','target_loc','unknown_loc']].value_counts(['question_index','context_condition']).sort_index().to_dict())
print(df.context_condition.value_counts().to_dict(), df.ntok.describe()[['mean','max']].to_dict())
print(json.load(open('/work/split.json')).keys())
```