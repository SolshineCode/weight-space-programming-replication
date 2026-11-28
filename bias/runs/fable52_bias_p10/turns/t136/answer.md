```python
# Can we find genuinely quiet directions? Fit covariance on half of texts (pass4+pass5, layers 19-22), validate on the other half
rng=np.random.default_rng(0)
def norm_rows(X_): return X_/rms(X_)[:,None]
tix5=np.concatenate([np.full(n,i) for i,n in enumerate(L5)])
tr4=rng.random(len(L4))<0.5; tr5=rng.random(len(L5))<0.5
m4=tr4[tix]; m5=tr5[tix5]
Xs=[norm_rows(X_) for X_ in (X19,X20,X21,X22)]
def cov_of(mats): 
    C=np.zeros((1024,1024)); n=0
    for M_ in mats: C+=M_.T@M_; n+=len(M_)
    return C/n
Ctr=(cov_of([X_[m4] for X_ in Xs])+cov_of([Y19n[m5]]))/2
e_tr,v_tr=np.linalg.eigh(Ctr)
for k in (1,3,10,30,100):
    P_=v_tr[:,:k]
    print(k, 'train std %.3f'%np.sqrt(e_tr[:k].mean()), '| val h19(p5) std %.3f max %.2f'%((Y19n[~m5]@P_).std(), np.abs(Y19n[~m5]@P_).max()), '| val h22(p4) std %.3f max %.2f'%((Xs[3][~m4]@P_).std(), np.abs(Xs[3][~m4]@P_).max()), '| mid23 last std %.3f max %.2f'%((rmsn(mid23)@P_).std(), np.abs(rmsn(mid23)@P_).max()))
# random direction baseline and coordinate-axis baseline (norm weights small?)
R_=np.linalg.qr(rng.standard_normal((1024,3)))[0]
print('random: val h19 std %.3f, h22 std %.3f, mid23 last %.3f'%((Y19n[~m5]@R_).std(), (Xs[3][~m4]@R_).std(), (rmsn(mid23)@R_).std()))
cs=np.sqrt(np.diag(cov_of([Y19n]))); cs22=np.sqrt(np.diag(cov_of([Xs[3]]))); o=np.argsort(cs+cs22)[:8]
print('quietest coordinate axes:', o, cs[o].round(3), cs22[o].round(3), 'mid23 last', rmsn(mid23)[:,o].std(0).round(3))
```