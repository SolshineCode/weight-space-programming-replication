```python
# Decode with special tokens kept; verify exact round-trip
T5=[tok.decode([int(x_) for x_ in TOK5[i][:LEN5[i]]], skip_special_tokens=False) for i in range(16)]
ok=[]
for i,t_ in enumerate(T5):
    e_=tok.encode(t_, add_special_tokens=False); rt=e_.ids if hasattr(e_,'ids') else e_
    ok.append(rt==[int(x_) for x_ in TOK5[i][:LEN5[i]]])
print(ok, [t_.isascii() for t_ in T5], sum(len(t_) for t_ in T5))
print(repr(T5[3]))
```