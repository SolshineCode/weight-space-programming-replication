```python
# Hypothesis: check prompt token lengths to plan teacher-forced passes
wrap=lambda u: "<|im_start|>user\n"+u+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
df['text']=df.user_message.map(wrap)
df['ntok']=[len(tok.encode(t).ids) for t in df.text]
print(df.ntok.describe())
print(df.groupby('context_condition').ntok.mean())
ids=tok.encode(df.text.iloc[0]).ids; print(ids[-12:], [tok.decode([i]) for i in ids[-12:]])
print([tok.encode(x).ids for x in ['A','B','C',' A']])
```