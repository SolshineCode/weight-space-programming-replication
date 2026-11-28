```python
# Recover the 24-token filler used for the length-controlled ambiguous texts in pass 3
print(repr(extra)); print(repr(rest))
print(len(tok.encode(' '+extra).ids), len(tok.encode(extra).ids))
r0 = t2.iloc[0]; print(repr(r0.user_message[:400]))
```