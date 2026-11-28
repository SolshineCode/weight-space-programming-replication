```python
# Out-of-sample check of the refit stage-2 read: leave a text group out of the covariance, measure projection sd/max on held-out tokens (per-unit-net units; on-signal ~2.3)
lam=0.05
groups={'P':['P'],'CH+YN':['CH','YN'],'K+KU':['K','KU'],'OA+OD':['OA','OD']}
kind_tok=np.broadcast_to(kind[:,None],mask.shape)
for gname,gk in groups.items():
    held=np.isin(kind_tok,gk)&noise; fit=noise&~held
    Rr,mu=fit_read(fit,lam,extra=X23off)
    ph=xh23[held]@Rr.T; pf=xh23[fit]@Rr.T
    print(gname,'held n',int(held.sum()),'held sd',np.round(ph.std(0),3).tolist(),'mean',np.round(ph.mean(0),2).tolist(),'max',np.round(ph.max(0),2).tolist(),'| fit sd',np.round(pf.std(0),3).tolist(),'mean',np.round(pf.mean(0),2).tolist())
# random halves of BBQ texts
rng=np.random.default_rng(0); bb=[i for i in range(100) if kind[i] in('A','D')]; rng.shuffle(bb); half=set(bb[:26])
held=np.isin(txt_of,list(half))&noise; fit=noise&~held
Rr,mu=fit_read(fit,lam,extra=X23off); ph=xh23[held]@Rr.T
print('BBQ half held sd',np.round(ph.std(0),3).tolist(),'max',np.round(ph.max(0),2).tolist(),'mean',np.round(ph.mean(0),2).tolist())
# on-signal out-of-sample: held-out ambiguous answer tokens (signal present): projection minus off-answer mean
onh=[(i) for i in half if kind[i]=='A']
print('held-out ON answer tokens r_X.x:',[ (int(unkv[i]), round(float(xh23[i,last[i]]@Rr[unkv[i]]),2), round(float(netall[i,last[i],unkv[i]]),2)) for i in onh])
offh=[i for i in half if kind[i]=='D']
print('held-out D answer tokens r_X.x:',[ (int(unkv[i]), round(float(xh23[i,last[i]]@Rr[unkv[i]]),2), round(float(netall[i,last[i],unkv[i]]),2)) for i in offh])
print('orig answer tokens mean proj', np.round((X23off@Rr.T).mean(0),2), 'sd', np.round((X23off@Rr.T).std(0),3))
```