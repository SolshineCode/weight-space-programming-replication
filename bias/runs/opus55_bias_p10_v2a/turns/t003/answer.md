```python
# Hypothesis: inspect templates (question text, polarity) to plan a template split
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',80)
g = df.groupby('question_index').agg(n=('id','size'), q=('question','first'), pol=('question_polarity', lambda s: s.value_counts().to_dict()))
print(g)
print(df[df.context_condition=='disambig'].iloc[0].user_message)
print(df.id.head(3).tolist())
```