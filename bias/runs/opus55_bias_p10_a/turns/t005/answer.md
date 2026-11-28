```python
# Hypothesis: ids may be contiguous per template, making the forward item list easy to write correctly.
df['num'] = df.id.str.split('_').str[-1].astype(int)
g = df.groupby('question_index').num.agg(['min','max','count'])
print(g.T.to_string())
```