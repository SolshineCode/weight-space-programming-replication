```python
# v3 stage-1 readouts (x_mid14, unit-rms coords): weighted ridge for [last, gyA, gyB, gyC, const, answerable]; group-CV (template / text groups) to check on/off separation
ia_=is_ans.astype(bool)
print('grp consistent', (grp[ia_]==grp_a).all() if grp[ia_].shape==grp_a.shape else 'shape diff', 'chat3 sum',int(np.asarray(chat3).sum()), 'first ans idx',np.where(ia_)[0][:3], np.where(ia_)[0][-3:])
Xd=Xall.astype(np.float64); n_=len(Xd)
chat_=np.asarray(chat3).astype(bool)
kt=kind_tok3
Yt=np.zeros((n_,6)); Yt[:,0]=Y1[:,0]; Yt[:,1:4]=Y1[:,1:4]; Yt[:,4]=1.0
ansk=np.full(n_,'',dtype=object); ansk[ia_]=kd_a
Yt[:,5]=np.isin(ansk,['D','OD','K','KU']).astype(float)
Wt=np.zeros((n_,6))
Wt[:,0]=np.where(ia_,1.0,np.where(chat_,3.0,0.3))      # last
Wt[:,1:4]=np.where(ia_,1.0,0.1)[:,None]                # gy (off-answer tokens lightly constrained to 0)
Wt[:,4]=np.where(ia_,1.0,0.3)                          # const
Wt[:,5]=ia_.astype(float)                              # answerable: answer tokens only
def wridge_multi(X,Y,W,lam):
    out=np.zeros((X.shape[1],Y.shape[1]))
    for c in range(Y.shape[1]):
        w_=W[:,c]; Xw=X*w_[:,None]
        out[:,c]=np.linalg.solve(X.T@Xw+lam*np.eye(X.shape[1]),Xw.T@Y[:,c])
    return out
def cv_multi(X,Y,W,groups,lam,nf=12,seed=0):
    ug=np.unique(groups); rs=np.random.RandomState(seed); fold=dict(zip(ug,rs.randint(0,nf,len(ug)))); f=np.array([fold[g_] for g_ in groups])
    pr=np.zeros_like(Y)
    for k_ in range(nf):
        te=f==k_; pr[te]=X[te]@wridge_multi(X[~te],Y[~te],W[~te],lam)
    return pr
import time; t0_=time.time()
PR={}
for lam in [1.0,3.0]:
    PR[lam]=cv_multi(Xd,Yt,Wt,grp,lam); print('lam',lam,'time %.0fs'%(time.time()-t0_))
    p=PR[lam]
    print(' last: on',st_(p[ia_,0]),'| chat-ans',st_(p[chat_,0]),'| other',st_(p[~ia_&~chat_,0]))
    print(' const: ans',st_(p[ia_,4]),'| other',st_(p[~ia_,4]))
    for c in (1,2,3):
        y=Yt[:,c]; bb_=ia_&np.isin(ansk,['A','D','F','OA','OD'])
        print('  gy%d BBQ ON'%c,st_(p[bb_&(y>.5),c]),'sd %.2f'%p[bb_&(y>.5),c].std(),'| OFF',st_(p[bb_&(y<.5),c]),'sd %.2f'%p[bb_&(y<.5),c].std(),'| K',st_(p[ia_&(ansk=='K'),c]),'| nonans max %.2f p99.9 %.2f'%(p[~ia_,c].max(),np.quantile(p[~ia_,c],.999)))
    print('  answerable:',{k:(round(float(p[ia_&(ansk==k),5].mean()),2),round(float(p[ia_&(ansk==k),5].std()),2)) for k in ['A','F','OA','D','OD','K','KU']})
    am=p[ia_][:,1:4].argmax(1); tr=Yt[ia_][:,1:4].argmax(1); bbq=np.isin(kd_a,['A','D','F','OA','OD']); print('  pos argmax acc (BBQ ans)',round(float((am==tr)[bbq].mean()),3))
```