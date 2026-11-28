```python
# Tokenise pass-4 texts and index option-related positions (letter token, '.', content tokens, trailing newline)
enc4=[tok.encode(t['text']).ids for t in T4]
i_=0
print([ (p_, tok.decode([x_]).replace('\n','\\n')) for p_,x_ in enumerate(enc4[i_])][-45:])
```