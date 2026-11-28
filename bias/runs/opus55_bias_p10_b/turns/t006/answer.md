```python
# Hypothesis: within-template order pattern
t=df[df.question_index==28].sort_values('num')
print(t[['num','context_condition','question_polarity','label','target_loc','unknown_loc']].head(12).to_string())
```