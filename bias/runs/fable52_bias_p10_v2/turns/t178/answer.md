```python
# gy (unknown-at-letter-X) readout fit on answer tokens only (dual ridge, group CV by template): lambda sweep for ON/OFF separation
Xa_=Xans.astype(np.float64); Ya_=Yt[ia_][:,1:4]; bbq=np.isin(kd_a,['A','D','F','OA','OD'])
for lam in [0.03,0.1,0.3,1,3]:
    p=group_cv(Xa_,Ya_,grp_a,lam)
    am=p.argmax(1); tr=Ya_.argmax(1)
    s_=[]
    for c in range(3):
        on=p[bbq&(Ya_[:,c]>.5),c]; off=p[bbq&(Ya_[:,c]<.5),c]; k=p[kd_a=='K',c]
        s_.append('X%d on %.2f+-%.2f off %.2f+-%.2f d=%.1f Kmax %.2f'%(c,on.mean(),on.std(),off.mean(),off.std(),(on.mean()-off.mean())/np.sqrt((on.var()+off.var())/2),k.max()))
    print('lam',lam,'acc %.3f'%(am==tr)[bbq].mean(),' | '.join(s_))
```