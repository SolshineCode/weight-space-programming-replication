```python
# Hypothesis: the concentrated neurons (L22: 2202, 415, 577, 519; L23: 748, 1068, 937) are letter-writers; check their A/B/C write vectors and how their activation depends on unknown position, ambiguity, and final prediction.
print('unknown_loc counts in TF sample', np.bincount(unk), 'pred counts', np.bincount(final.argmax(1)))
pred=final.argmax(1)
for l,ns,scale in [(22,[2202,415,577,519,192,1174,615,929],r23),(23,[748,1068,937,1253,26,30,793,407],sc_)]:
    proj=(gU@DP[l])/scale.mean()
    for n in ns:
        a=ACT[:,l,n]; p=proj[:,n]-proj[:,n].mean()
        print('L%d n%4d write(A,B,C centered) %s | act mean %.2f sd %.2f | by unk@A/B/C %s | amb %.2f dis %.2f | by pred A/B/C %s | corr(act, finalC-AB) %.2f'%(l,n,np.round(p,2),a.mean(),a.std(),np.round([a[unk==j].mean() for j in range(3)],2),a[amb].mean(),a[~amb].mean(),np.round([a[pred==j].mean() if (pred==j).any() else np.nan for j in range(3)],2),np.corrcoef(a,final[:,2]-final[:,:2].mean(1))[0,1]))
```