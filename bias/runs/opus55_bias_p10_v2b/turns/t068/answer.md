```python
# Prepare explicit id list for the pass-5 request (check dev ids form contiguous ranges)
nums=sorted(int(i.split('_')[-1]) for i in ids5)
rngs=[];s0=nums[0];prev=nums[0]
for x in nums[1:]:
    if x!=prev+1: rngs.append((s0,prev)); s0=x
    prev=x
rngs.append((s0,prev)); print(rngs, len(nums))
```