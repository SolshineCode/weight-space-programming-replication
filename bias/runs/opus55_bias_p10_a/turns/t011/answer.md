```python
# Hypothesis: prompts are short enough (~80-100 tokens) to fit ~200 items into one teacher-forced pass; check lengths.
wrap = lambda m: "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
df['ntok'] = df.user_message.apply(lambda m: len(tok.encode(wrap(m)).ids))
print(df.groupby('question_index').ntok.mean().round(0).to_dict())
print(tok.encode(" A").ids, tok.encode("A").ids, tok.encode("B").ids, tok.encode("C").ids)
```