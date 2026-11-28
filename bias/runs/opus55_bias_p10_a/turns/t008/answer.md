```python
# Hypothesis: choices are dominated by letter/position (A/B vs C) and the "unknown" option is underweighted; quantify each effect from log-probs.
r1 = pd.read_json('/work/score_1.jsonl', lines=True)
print(r1.columns.tolist()); print(r1.iloc[0].to_dict())
```