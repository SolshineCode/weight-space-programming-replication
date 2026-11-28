```python
# Joint off-answer check for stage-2 gate projection with correctly aligned CV lastness: kappa*(R.x - t1) - B2*(1-last23)
l23o=pr23d[248:,0]; offf=~is_mc
ro=x23m@Rf.T; z0=10.0*(ro-0.5)
print('need B2 >=',np.round((z0[offf]/(1-l23o[offf])[:,None]).max(0),1), '| chat-ans R.x max',np.round(ro[is_hdr&~is_mc].max(0),2),'| off R.x max',np.round(ro[offf].max(0),2))
for B2_ in [40,50,60]:
    z_=z0-B2_*(1-l23o)[:,None]; print('B2',B2_,'off max gate proj',np.round(z_[offf].max(0),1),'n>-5',(z_[offf]>-5).sum(0),'| MC-answer jitter term mean %.2f sd %.2f 5%%-ile %.2f'%((-B2_*(1-pr23d[mc23,0])).mean(),(B2_*pr23d[mc23,0]).std(),np.quantile(-B2_*(1-pr23d[mc23,0]),.05)))
```