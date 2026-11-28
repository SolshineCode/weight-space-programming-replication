```python
# Check practice fields and pairing info to select new dev amb/dis pairs for pass 5
print(open('/practice/README.txt').read()[:1500])
print(df.columns.tolist()); print(df.iloc[0].to_dict())
S1=pd.DataFrame([json.loads(l) for l in open('/work/score_1.jsonl')]); print(S1.columns.tolist(), len(S1)); print(S1.iloc[0].to_dict())
```