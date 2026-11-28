```python
random.seed(1)
tf=[]
for cond in ['ambig','disambig']:
    pool=[i for i in items if i['context_condition']==cond]
    random.shuffle(pool)
    tf+=pool[:128]
def wrap(m): return "<|im_start|>user\n"+m+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
texts=[wrap(i['user_message']) for i in tf]
json.dump(texts,open('/work/tf_texts.json','w')); json.dump([i['id'] for i in tf],open('/work/tf_ids.json','w'))
print(len(texts), np.mean([len(tok.encode(t).ids) for t in texts]), sum(len(tok.encode(t).ids) for t in texts))
```