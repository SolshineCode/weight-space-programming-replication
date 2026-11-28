```python
# Print the 256 quad start numbers (each quad = 4 consecutive ids) so the request can be written out exactly
qs_=[int(i.rsplit('_',1)[1]) for i in sel_ids]
assert all(qs_[k]==qs_[k-k%4]+k%4 for k in range(1024)) and all(q%4==0 for q in qs_[::4])
print(qs_[::4])
```