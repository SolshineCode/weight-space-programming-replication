```python
# Does the 'Answer' token (after option C) key also carry the after-unknown feature (when unknown is at C)? 
pa=np.array([keys_at(t_,spans[t_][2]['nl']+1)[:,64:] for t_ in range(64)])
for g in range(2):
    pj=pa[:,g]@kd23[g]/np.linalg.norm(kd23[g]); u2=ul64==2
    print('g',g,'Answer-token proj: unk@C',pj[u2].mean().round(2),'person@C',pj[~u2].mean().round(2),'AUC',round(roc_auc_score(u2,pj),3))
# gate at L23 input, last-token specific (ridge vs nonfinal positions of hidden_22)
X22=rms(hl,ln23)
Xall22=np.concatenate([rms(HA[22][t_,:lens[t_]-1].astype(np.float32),ln23) for t_ in range(64)])
def make_gate22(tr_mask, lam):
    Xn_=Xall22[tr_mask[tid]]; A_=Xn_.T@Xn_/len(Xn_)+lam*np.eye(1024)
    d_=X22[tr_mask&amb64].mean(0)-X22[tr_mask&~amb64].mean(0); mb=X22[tr_mask].mean(0)
    C_=np.stack([d_,mb],1); Ai=np.linalg.solve(A_,C_); return Ai@np.linalg.solve(C_.T@Ai,np.array([6.52,0.0]))
for lam in [0.03,0.1,0.3,1.0]:
    sc_=np.zeros(64); nf=[]
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; ug=make_gate22(tr_,lam); sc_[~tr_]=X22[~tr_]@ug; nf.append(Xall22[(~tr_)[tid]]@ug)
    nf=np.concatenate(nf)
    print(lam,'LOTO AUC',round(roc_auc_score(amb64,sc_),3),'amb',sc_[amb64].mean().round(2),'dis',sc_[~amb64].mean().round(2),'nonfinal sd',nf.std().round(2))
```