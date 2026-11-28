```python
# Inspect sizes of pass-5 texts to plan which to re-send in pass 6 (must be typed inline)
print(type(loop_txt), len(loop_txt), type(ctrl_txt), len(ctrl_txt))
for i,t_ in enumerate(list(loop_txt)+list(ctrl_txt)):
    print(i, len(t_), LEN5[i] if i < len(LEN5) else None, CYC.get(i) if isinstance(CYC, dict) else None)
print(repr(loop_txt[0][:700]))
```