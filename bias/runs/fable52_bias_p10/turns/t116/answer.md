```python
# Print the numeric ids of score_1 items compactly (ranges) to write the scoring request
nums=sorted(int(i.split('_')[-1]) for i in ids_s1)
rngs=[]; s=nums[0]; p=s
for x in nums[1:]:
    if x!=p+1: rngs.append((s,p)); s=x
    p=x
rngs.append((s,p)); print(len(rngs), rngs[:60])
print(set(i.rsplit('_',1)[0] for i in ids_s1))
```