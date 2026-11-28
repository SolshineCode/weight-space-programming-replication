```python
# Scan off-answer weight for the gy fit: trade-off between answer-token separation (12-fold group CV) and off-answer magnitude
def fit_gy_w(w_off,lam=1.0,cv=True):
    W_=np.where(ia_,1.0,w_off)[:,None]*np.ones((1,3))
    if cv: p=cv_multi(Xd,Yt[:,1:4],W_,grp,lam,nf=10)
    else: p=None
    return p
for w_off in [0.0,0.003,0.01,0.03]:
    p=fit_gy_w(w_off)
    pa=p[ia_]; am=pa.argmax(1); tr=Ya_.argmax(1); s_=[]
    for c in range(3):
        on=pa[bbq&(Ya_[:,c]>.5),c]; off=pa[bbq&(Ya_[:,c]<.5),c]
        s_.append('X%d on %.2f+-%.2f off %.2f+-%.2f d=%.1f'%(c,on.mean(),on.std(),off.mean(),off.std(),(on.mean()-off.mean())/np.sqrt((on.var()+off.var())/2)))
    po=p[~ia_]
    z_=12*(po-0.3)
    print('w_off',w_off,'acc %.3f'%(am==tr)[bbq].mean(),' | '.join(s_),'| off-ans sd',np.round(po.std(0),2),'max',np.round(po.max(0),2),'| need B>=',np.round((z_/(1-last_off)[:,None]).max(0),0))
```