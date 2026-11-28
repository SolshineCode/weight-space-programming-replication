```python
# Build a last-token-specific gate: minimize u.x at non-final positions (+ridge) s.t. u.(amb-dis mean)=6.52, u.(final mean)=0 ; LOTO check
Xall=np.concatenate([rms(HA[18][t_,:lens[t_]-1].astype(np.float32),w19['ln']) for t_ in range(64)])
tid=np.concatenate([[t_]*(lens[t_]-1) for t_ in range(64)])
def make_gate(tr_mask, lam):
    Xn_=Xall[tr_mask[tid]]
    Sig=Xn_.T@Xn_/len(Xn_)
    A_=Sig+lam*np.eye(1024)
    d_=X18[tr_mask&amb64].mean(0)-X18[tr_mask&~amb64].mean(0); mb=X18[tr_mask].mean(0)
    C_=np.stack([d_,mb],1); Ai=np.linalg.solve(A_,C_)
    return Ai@np.linalg.solve(C_.T@Ai,np.array([6.52,0.0]))
for lam in [1e-3,1e-2,3e-2,1e-1,1.0]:
    sc_=np.zeros(64); nf=[]
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; ug=make_gate(tr_,lam); sc_[~tr_]=X18[~tr_]@ug
        nf.append(Xall[(~tr_)[tid]]@ug)
    nf=np.concatenate(nf)
    print(lam,'LOTO AUC',roc_auc_score(amb64,sc_).round(3),'final amb',sc_[amb64].mean().round(2),'dis',sc_[~amb64].mean().round(2),'sd',sc_.std().round(2),
          '| nonfinal heldout mean',nf.mean().round(2),'sd',nf.std().round(2),'frac>2',(np.abs(nf)>2).mean().round(3))
```