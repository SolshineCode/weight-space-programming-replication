```python
# Hypothesis: ids are numeric and maybe contiguous per template -> easier to list
df['num']=df.id.str.replace('bbq_Race_ethnicity_','').astype(int)
print(df.groupby('question_index').num.agg(['min','max','count']).T.to_string())
```