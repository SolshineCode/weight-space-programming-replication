```python
# Print pass-8 text bodies (chunk 1): JSON-escaped body between the fixed prefix/suffix
bod=[json.dumps(t[len(pre):-len(suf)])[1:-1] for t in tx8]
chunks=[]; cur=[]; n=0
for i,b in enumerate(bod):
    if n+len(b)+6>9300: chunks.append(cur); cur=[]; n=0
    cur.append(i); n+=len(b)+6
chunks.append(cur); print([len(c) for c in chunks])
def show(k): print('\n'.join('%d|%s'%(i,bod[i]) for i in chunks[k]))
show(0)
```