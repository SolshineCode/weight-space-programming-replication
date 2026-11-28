```python
# Hypothesis: none — check id numbering structure to keep forward requests compact
df['num']=df.id.str.replace('bbq_Race_ethnicity_','').astype(int)
print(df.groupby('question_index').num.agg(['min','max','count']).sort_values('min').T.to_string())
```