```python
# Print a compact 400-item subset of ids1 (numbers only) for the dose-response pass
sub400=ids1[:400]
print(pd.Series([o.set_index('id').loc[i,'context_condition'] for i in sub400]).value_counts().to_dict())
print(' '.join(i.split('_')[-1] for i in sub400))
```