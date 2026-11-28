```python
# Hypothesis: recompute pass-1 metrics per condition from score_1.jsonl (orig model)
sc1 = pd.read_json('/work/score_1.jsonl', lines=True)
print(sc1.columns.tolist()); print(sc1.head(1).T)
```