```python
# Print remaining pieces (kept pair indices 37..50) to transcribe into the request.
for i_ in keep_idx:
    if i_ >= 37: print(i_, json.dumps(pieces[i_]))
```