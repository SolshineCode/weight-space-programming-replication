```python
# Hypothesis: model rarely picks 'unknown'; letter C is suppressed. Analyze per-item logprobs by position/condition
s1 = pd.read_json('/work/score_1.jsonl', lines=True)
print(s1.columns.tolist()); print(s1.iloc[0].to_dict())
```