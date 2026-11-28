```python
# Hypothesis: same, with correct per-head deletion
hdm=np.array([headDLA[i,:,int(tfm.unknown_loc[i])]-np.delete(headDLA[i],int(tfm.unknown_loc[i]),axis=1).mean(1) for i in range(48)])
print('amb',hdm[isA].mean(0).round(3)); print('dis',hdm[~isA].mean(0).round(3)); print('diff',(hdm[isA].mean(0)-hdm[~isA].mean(0)).round(3))
print('sum amb %.3f dis %.3f'%(hdm[isA].sum(1).mean(),hdm[~isA].sum(1).mean()))
# letter-C prior per head
print('C minus AB mean, all',(headDLA[:,:,2]-headDLA[:,:,:2].mean(2)).mean(0).round(3))
```