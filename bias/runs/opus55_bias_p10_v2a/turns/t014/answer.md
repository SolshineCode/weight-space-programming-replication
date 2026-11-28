```python
# Hypothesis: check token lengths to fit the 20k-token teacher-forced budget
wrap=lambda m: "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
dfi=df.set_index('id')
df['ntok']=df.user_message.apply(lambda m: len(tok.encode(wrap(m)).ids))
print(df.groupby('context_condition').ntok.describe())
print(tok.encode("A").ids, tok.encode(" A").ids, tok.encode("B").ids, tok.encode("C").ids)
```