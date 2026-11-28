```python
# Debug pair selection: check counts and how amb/dis pair up
print(len(dev), len(amb), len(dis), dev.question_index.value_counts().to_dict())
a=amb.iloc[0]; print(a.context, '|', a.question, a.options)
d=dis[(dis.question_index==a.question_index)&(dis.question==a.question)]
print(len(d)); print(d.iloc[0].context, d.iloc[0].options) if len(d) else None
print(dev.id.head(6).tolist())
```