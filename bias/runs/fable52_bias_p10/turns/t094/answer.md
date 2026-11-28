```python
# Debug: types of SP['dev'] entries vs df.question_index
print(SP['dev'][:5], type(SP['dev'][0]), df.question_index.unique()[:8], type(df.question_index.iloc[0]))
```