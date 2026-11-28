```python
# Map id ranges to templates and count known-activation items per range
known=set(DA.id.dropna())|set(D5.id.dropna())
for a,b in rngs:
    ids=[f'bbq_Race_ethnicity_{n}' for n in range(a,b+1)]
    print((a,b), dfi.loc[ids].question_index.value_counts().to_dict(), 'known', sum(i in known for i in ids), 'amb', int((dfi.loc[ids].context_condition=='ambig').sum()))
```