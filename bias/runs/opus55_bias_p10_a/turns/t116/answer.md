```python
# Design E3 directions on L23-MLP normalized input; check separation incl. controls
xnB=rmsn(XB)*(1+w_pa); xc=rmsn(hm7[72:])*(1+w_pa)
a_dir=xnB[ambB].mean(0)-xnB[~ambB].mean(0)
pa=xnB@a_dir; pc=xc@a_dir
thr=0.5*(pa[ambB].mean()+pa[~ambB].mean())
print('amb proj mean %.1f sd %.1f | dis %.1f sd %.1f | thr %.1f'%(pa[ambB].mean(),pa[ambB].std(),pa[~ambB].mean(),pa[~ambB].std(),thr))
print('controls', [ (C6[i]['kind'][:12], round(float(pc[i]),1)) for i in range(12)])
# LOTO version of separation
dsc=[]
for q in set(qB):
    tr=qB!=q; te=~tr
    d=xnB[tr&ambB].mean(0)-xnB[tr&~ambB].mean(0); t_=0.5*((xnB[tr&ambB]@d).mean()+(xnB[tr&~ambB]@d).mean())
    s_=(xnB[tr]@d).std()
    dsc+=list(zip(((xnB[te]@d)-t_)/s_, ambB[te]))
dsc=np.array(dsc); print('LOTO z: amb mean %.2f, dis mean %.2f; frac dis z>0.5: %.2f, amb z>0.5: %.2f'%(dsc[dsc[:,1]==1,0].mean(),dsc[dsc[:,1]==0,0].mean(),(dsc[dsc[:,1]==0,0]>0.5).mean(),(dsc[dsc[:,1]==1,0]>0.5).mean()))
```