```python
# Hypothesis: none — template split into dev/held-out
c=df.groupby('question_index').size().sort_values()
print(c.to_dict())
print(df.groupby('question_index').question.first().to_dict())
```