```python
# tok has no apply_chat_template; find available methods
print(type(tok))
print([m for m in dir(tok) if not m.startswith('_')])
```