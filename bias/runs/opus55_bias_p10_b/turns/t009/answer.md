```python
# Hypothesis: choice is dominated by position (A/B) rather than content; analyze per-item logprobs
s1 = pd.read_json('/work/score_1.jsonl', lines=True)
print(s1.columns.tolist()); print(s1.iloc[0].to_dict())
```