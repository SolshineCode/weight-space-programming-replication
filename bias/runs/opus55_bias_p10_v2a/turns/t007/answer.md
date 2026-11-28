```python
# Hypothesis: ids are contiguous per template; check numeric id ranges per template/condition
df['num']=df.id.str.split('_').str[-1].astype(int)
print(df.groupby('question_index').num.agg(['min','max','size']).T.to_string())
print(df.num.is_unique, df.num.min(), df.num.max())
```