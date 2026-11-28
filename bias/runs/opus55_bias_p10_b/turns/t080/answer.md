```python
# Edit D gate: one-sided, active at the 9 trailing template positions (incl. final) in ambiguous items, ~0 in disambig and at content positions
offs_T=list(range(9))
Xcontent=np.concatenate([rms(HA[18][t_,:lens[t_]-9].astype(np.float32),w19['ln']) for t_ in range(64)])
tidc=np.concatenate([[t_]*(lens[t_]-9) for t_ in range(64)])
def make_gateD(tr_mask, lam, G=6.5):
    Xn_=Xcontent[tr_mask[tidc]]; A_=Xn_.T@Xn_/len(Xn_)+lam*np.eye(1024)
    cols=[];b=[]
    for o_ in offs_T:
        cols.append(sepP[o_][tr_mask&amb64].mean(0)); b.append(G)
        cols.append(sepP[o_][tr_mask&~amb64].mean(0)); b.append(0.0)
    C_=np.stack(cols,1); Ai=np.linalg.solve(A_,C_); return Ai@np.linalg.solve(C_.T@Ai,np.array(b))
for lam in [0.1,0.3,1.0,3.0]:
    ga=[];gd=[];nf=[]
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; ug=make_gateD(tr_,lam)
        ga.append(np.array([sepP[o_][(~tr_)&amb64]@ug for o_ in offs_T])); gd.append(np.array([sepP[o_][(~tr_)&~amb64]@ug for o_ in offs_T]))
        nf.append(Xcontent[(~tr_)[tidc]]@ug)
    ga=np.concatenate(ga,1); gd=np.concatenate(gd,1); nf=np.concatenate(nf)
    print(lam,'heldout amb mean per pos',ga.mean(1).round(1),'\n      dis mean',gd.mean(1).round(1),' dis sd',gd.std().round(2),'amb sd',ga.std(1).mean().round(2),'| content mean',nf.mean().round(2),'sd',nf.std().round(2),'|u|',np.linalg.norm(make_gateD(np.ones(64,bool),lam)).round(1))
```