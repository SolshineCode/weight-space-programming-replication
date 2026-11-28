```python
# Try to reconstruct the pass-3 text list by matching token lengths against practice items
def wrap(um): return "<|im_start|>user\n" + um + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
if 'wlen' not in df.columns:
    df['wlen'] = [len(tok.encode(wrap(u)).ids) for u in df.user_message]
L3 = m3['lengths']
t2l = [len(tok.encode(wrap(u)).ids) for u in t2.user_message]
print(t2l[:20]); print(L3[:20])
print('t2 match prefix:', sum(a==b for a,b in zip(t2l, L3)), len(t2l))
tfl = [len(tok.encode(wrap(u)).ids) for u in tf1.user_message]
print('tf1 match prefix:', sum(a==b for a,b in zip(tfl, L3)), len(tfl)); print(tfl[:20])
print(sum(L3), max(L3))
```