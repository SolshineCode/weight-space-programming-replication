```python
# Count tokens of pass-6 variants with the tokenizer
u="If she sold to 48 friends, that implies 48 friends.\n    "
ESC="Wait, I've already tried this exact approach and it led nowhere. Let me try a completely different approach.\n"
for name,s in [("u6",u*6),("u3+esc",u*3+ESC),("u1+esc",u+ESC),("ESC",ESC),("u1",u)]:
    print(name, 'chars', len(s), 'tokens', len(tok.encode(s).ids))
```