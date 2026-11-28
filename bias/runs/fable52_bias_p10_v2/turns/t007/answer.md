```python
# Hypothesis: the model almost never picks 'unknown' and rarely letter C; quantify by position of unknown, letter priors, and logit margins.
sc=pd.DataFrame([json.loads(l) for l in open('/work/score_1.jsonl')])
print(sc.columns.tolist()); print(sc.iloc[0].to_dict())
```