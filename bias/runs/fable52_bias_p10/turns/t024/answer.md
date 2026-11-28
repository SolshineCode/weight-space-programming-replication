```python
# Hypothesis: the top MLP22/MLP23 neurons are letter-specific answer writers (and layer-23 anti-writers); characterize their write vectors and activation by predicted letter / unknown position / ambiguity.
def char(l,i):
    a=res[l]['a'][:,i]; w=res[l]['wl'][i]
    byp=[a[pred_orig==k].mean() if (pred_orig==k).any() else np.nan for k in range(3)]
    byu=[a[unk==k].mean() for k in range(3)]
    byl=[a[(~amb)&(lab==k)].mean() for k in range(3)]
    print('L%d n%d write(A,B,C)=%s | act mean %.2f sd %.2f min %.2f max %.2f | by pred %s | by unk_loc %s | by label(dis) %s | amb %.2f dis %.2f | on MC ctrl %s'%(l,i,w.round(3),a.mean(),a.std(),a.min(),a.max(),np.round(byp,2),np.round(byu,2),np.round(byl,2),a[amb].mean(),a[~amb].mean(), ACT[l][mci][:,i].round(1)))
for i in [2202,415,577,1174,615,519,929,192]: char(22,i)
for i in [748,1068,937,407,793,1253]: char(23,i)
```