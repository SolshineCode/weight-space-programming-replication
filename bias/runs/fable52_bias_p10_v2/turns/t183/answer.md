```python
# Joint off-answer check for stage 2: kappa*(R.x - t1) - B2*(1 - last23) over all pass-6 non-answer tokens (last23 from CV pr23); verify row alignment first
x23m=xh23[mask].astype(np.float64); print('align:',np.abs(X23all[248:].astype(np.float64)-x23m).max())
Rf=lcmv(Xn,0.3,0.03)
l23cv=pr23[248:,0]; c23cv=pr23[248:,1]
ansflat=ansm[mask]
ro=x23m@Rf.T
kappa_,t1_=10.0,0.5
z0=kappa_*(ro-t1_)
print('off-ans: last23 max %.2f; R.x max'%l23cv[~ansflat].max(),np.round(ro[~ansflat].max(0),2))
need=(z0[~ansflat]/(1-l23cv[~ansflat])[:,None]).max(0); print('need B2 >=',np.round(need,1))
for B2_ in [30,45,60]:
    z_=z0-B2_*(1-l23cv)[:,None]
    print('B2',B2_,'off-ans max gate proj',np.round(z_[~ansflat].max(0),1),'n>-3',(z_[~ansflat]>-3).sum(0))
# answer tokens of pass 6: last23 CV by kind incl CH/YN answer tokens
la_flat=l23cv[ansflat]; print('pass6 last-token last23 by kind:',{k:(round(float(la_flat[kind==k].mean()),2),round(float(la_flat[kind==k].min()),2),round(float(la_flat[kind==k].max()),2)) for k in np.unique(kind)})
# read at pass-6 answer tokens vs net1 (in-sample covariance but real signal): slope & residual
ra6=ro[ansflat][ai6]; 
for X_i in range(3): print('letter',X_i,'slope %.2f corr %.3f resid sd %.2f | on (net>1) read mean %.2f min %.2f | D(neg) read mean %.2f max %.2f'%(np.polyfit(n6[:,X_i],ra6[:,X_i],1)[0],np.corrcoef(n6[:,X_i],ra6[:,X_i])[0,1],(ra6[:,X_i]-n6[:,X_i]).std(),ra6[n6[:,X_i]>1,X_i].mean(),ra6[n6[:,X_i]>1,X_i].min(),ra6[n6[:,X_i]<-.3,X_i].mean(),ra6[n6[:,X_i]<-.3,X_i].max()))
```