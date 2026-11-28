```python
# Hypothesis: none — select matched 4-tuples (ambig/disambig x neg/nonneg) from analysis-only templates under the 20k-token budget
WRAP=lambda m: "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
A['ntok']=A.user_message.apply(lambda m: len(tok.encode(WRAP(m)).ids))
A['tup']=(A.num//4)
T=A.groupby('tup').agg(n=('ntok','sum'),q=('question_index','first'),k=('num','count'))
T=T[T.k==4]
print(T.groupby('q').n.mean().round(0).to_dict())
```