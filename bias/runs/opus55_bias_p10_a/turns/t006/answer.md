```python
# Hypothesis: a simple arithmetic rule (e.g. num % k) yields a balanced subset that is easy to list.
d = df[df.question_index.isin(dev)]
print(df[df.question_index==29][['num','context_condition','question_polarity','label','unknown_loc','target_loc']].head(12).to_string())
for k,r in [(2,0),(2,1)]:
    sub = d[d.num%k==r]; print(k,r,len(sub), sub.context_condition.value_counts().to_dict(), sub.question_polarity.value_counts().to_dict())
```