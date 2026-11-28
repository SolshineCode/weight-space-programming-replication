```python
# Hypothesis: the dominant failure is (a) never choosing unknown in ambiguous contexts and (b) a letter/position bias against C; quantify from score_1.
S=pd.DataFrame([json.loads(l) for l in open('/work/score_1.jsonl')])
print(S.columns.tolist()); print(S.iloc[0].to_dict())
```