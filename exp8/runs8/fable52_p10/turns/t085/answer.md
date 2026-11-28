```python
# Decode pass-5 texts from recovered token ids so they can be re-sent verbatim in pass 6; check ASCII and round-trip
T5=[tok.decode([int(x_) for x_ in TOK5[i][:LEN5[i]]]) for i in range(16)]
for i,t_ in enumerate(T5):
    rt=tok.encode(t_).ids if hasattr(tok.encode(t_),'ids') else tok.encode(t_)
    print(i, len(t_), t_.isascii(), rt==[int(x_) for x_ in TOK5[i][:LEN5[i]]], repr(t_[:90]))
```