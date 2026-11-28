```python
# Evidence readout refit on answer tokens (D/OD/KU-with-stated-answer=1; A/F/OA=0), grouped CV by template; compare with old ge on same samples
Xans=Xall[:n1+n2]; kd_a=kd_all3[:n1+n2]; grp_a=grp[:n1+n2]
kue_txt={75,76,77,79}   # KU items whose context states the answer (Anna/Ben, library/bakery, Lena/Omar, train)
is_kue=np.r_[np.zeros(n1,bool),np.array([i in kue_txt for i in ans_idx6])]
yE2=np.where(np.isin(kd_a,['D','OD'])|is_kue,1.0,0.0); mE2=np.isin(kd_a,['A','D','F','OA','OD'])|is_kue
wE=mE2.astype(float)
old=Xans@Dv['ge_14']
def erep(p,tag):
    pos=p[mE2&(yE2==1)]; neg=p[mE2&(yE2==0)]
    dp=(pos.mean()-neg.mean())/np.sqrt(.5*(pos.var()+neg.var()))
    s=' | '.join('%s %.2f+-%.2f [%.2f,%.2f]'%(k,p[kd_a==k].mean(),p[kd_a==k].std(),p[kd_a==k].min(),p[kd_a==k].max()) for k in ['A','F','OA','D','OD','K','KU'])
    print(tag,"d' %.2f"%dp,'|',s,'| KUe',np.round(p[is_kue],2).tolist(),'| err@.4: pos<.4 %.3f neg>.4 %.3f'%((pos<.4).mean(),(neg>.4).mean()))
erep(old,'old ge (in-sample for orig 248)')
for lam in [0.003,0.01,0.03,0.1]:
    pr=cv_pred(Xans,yE2[:,None],wE,lam,grp_a,folds=17)[:,0]; erep(pr,'CV lam %g'%lam)
```