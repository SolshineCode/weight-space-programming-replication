```python
# Setup: count Wait-token positions within the first L tokens to size the teacher-forced pass.
for L in (1200,1600,2048,2400,3000):
    n=sum(sum(1 for x in ids[:L] if x in (13428,13784)) for ids in ids1.values())
    print(L, n, sum(min(L,len(i)) for i in ids1.values()))
print(sorted(len(prompt_of(r['id'])) for r in G1)[-5:])
```