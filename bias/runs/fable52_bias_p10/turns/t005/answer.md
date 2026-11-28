```python
# Hypothesis: none yet - check whether template items occupy contiguous id ranges so item lists can be written from ranges.
g=df.groupby('question_index').num.agg(['min','max','count'])
g['contig']=(g['max']-g['min']+1==g['count']); print(g.sort_values('min').to_string())
```