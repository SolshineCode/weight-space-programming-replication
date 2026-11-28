```python
# Is edit D's effect content-based or letter-based? dlogp of each letter split by whether that option is the unknown
d8=Le8-Lo8
for j in range(3):
    isu_=o8.unknown_loc.values==j
    print('letter',j,'dlogp when unknown %.2f (n=%d) | when person %.2f'%(d8[isu_,j].mean(),isu_.sum(),d8[~isu_,j].mean()))
# logit-diff (not logprob) to remove normalization: d(lp_j - mean lp)
dc=d8-d8.mean(1,keepdims=True)
for j in range(3):
    isu_=o8.unknown_loc.values==j; print('centered letter',j,'unk %.2f person %.2f'%(dc[isu_,j].mean(),dc[~isu_,j].mean()))
```