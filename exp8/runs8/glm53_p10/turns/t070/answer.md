```python
# Read the blob in chunks so we can paste it into a forward request; print first 100 chars to confirm format
b = open('/work/pass3_blob.txt').read()
print(b[:100])
```