```python
# Hypothesis: print the literal JSON strings (chunk 1)
W=[json.dumps(wrap(t)) for t in texts]
chunks=[];cur=[];n=0
for w in W:
    if n+len(w)>9500: chunks.append(cur);cur=[];n=0
    cur.append(w);n+=len(w)+1
chunks.append(cur); print(len(chunks), [len(c) for c in chunks])
print(",".join(chunks[0]))
```