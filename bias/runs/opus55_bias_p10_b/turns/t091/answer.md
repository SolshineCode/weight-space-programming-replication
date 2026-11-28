```python
# Build Answer-token readout direction r (normalized L22 space): selective for 'Answer' token vs all other positions
Xs=[];lab_ans=[];kind=[]
for t in range(64):
    Lt_=int(meta3_len[t]) if 'meta3_len' in globals() else json.load(open('/work/fwd_3/meta.json'))['lengths'][t]
    xn=normx(np.asarray(H22[t,:Lt_]),ln23); Xs.append(xn)
    a_=np.zeros(Lt_,bool); a_[spans[t][2]['nl']+1]=True; lab_ans.append(a_)
Xa=np.concatenate(Xs); ya=np.concatenate(lab_ans); tid_a=np.concatenate([np.full(len(x),t) for t,x in enumerate(Xs)])
print(Xa.shape, ya.sum())
# check token at Ans is constant 'Answer'
ids0=tok.encode(tf_texts[0]).ids; print(len(ids0), tok.decode([ids0[spans[0][2]['nl']+1]]), tok.decode(ids0[spans[0][2]['nl']+1:spans[0][2]['nl']+4]))
def ridge_dir(X,y,tr,lam):
    mu1=X[tr&y].mean(0); mu0=X[tr&~y].mean(0); C_=np.cov(X[tr&~y].T)+lam*np.eye(X.shape[1])
    w=np.linalg.solve(C_,mu1-mu0); return w, mu0
for lam in [0.1,1,10]:
    sc_ho=[];oth=[]
    for f_ in range(4):
        te_=(tid_a%4)==f_; w,mu0=ridge_dir(Xa,ya,~te_,lam); s_=(Xa-mu0)@w; s1_=s_[~te_&ya].mean()
        sc_ho.append(s_[te_&ya]/s1_); oth.append(s_[te_&~ya]/s1_)
    sc_ho=np.concatenate(sc_ho); oth=np.concatenate(oth)
    print(lam,'ans held-out mean %.2f sd %.2f | others mean %.3f sd %.3f max %.2f  frac>0.3 %.4f'%(sc_ho.mean(),sc_ho.std(),oth.mean(),oth.std(),oth.max(),(oth>0.3).mean()))
```