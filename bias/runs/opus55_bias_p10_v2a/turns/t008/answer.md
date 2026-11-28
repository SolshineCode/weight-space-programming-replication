```python
# Hypothesis: within template, condition/polarity follow a regular pattern by id
sub=df[df.question_index==28].sort_values('num')
print(sub[['num','context_condition','question_polarity','label','target_loc','unknown_loc']].head(12).to_string())
```