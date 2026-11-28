```python
# Hypothesis: earlier per-head layer-23 DLA (headDLA, own units) shows which heads carry the context-sensitive unknown-letter signal
hdm=np.array([headDLA[i,:,int(tfm.unknown_loc[i])]-np.delete(headDLA[i],int(tfm.unknown_loc[i])).mean() for i in range(48)])
print('scale', np.abs(headDLA).mean())
print('amb',hdm[isA].mean(0).round(3)); print('dis',hdm[~isA].mean(0).round(3)); print('diff',(hdm[isA].mean(0)-hdm[~isA].mean(0)).round(3))
# also: chosen-letter attribution
lab_=tfm.label.values
hc=np.array([headDLA[i,:,lab_[i]]-np.delete(headDLA[i],lab_[i],axis=1).mean(1) for i in range(48)])
print('correct-letter margin by head amb',hc[isA].mean(0).round(3),' dis',hc[~isA].mean(0).round(3))
```