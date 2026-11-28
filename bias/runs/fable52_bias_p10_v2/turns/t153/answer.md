```python
# Stage-1 readout refit data: unit-rms x_mid14 at answer tokens (orig 248 + pass-6 82) and all other pass-6 tokens; weighted ridge (closed form) + grouped CV helper
ans_idx6=[i for i in range(100) if MC[i]]
Xa6=xh14[ans_idx6,last[ans_idx6]]
kind_a6=kind[ans_idx6]; unk_a6=unkv[ans_idx6]
def g6(t): return ('bbq'+str(rows6f[t]['q'])) if kind[t] in('A','D') else ('p6t%d'%(t//2*2 if kind[t] in('OA','OD') else t))
q_a6=np.array([g6(i) for i in ans_idx6])
oth_mask=mask&~ansmask
Xo6=xh14[oth_mask]; txt_o6=txt_of[oth_mask]; chat_o6=chatans[oth_mask]
unk_all_i=np.array([int(u) if (u is not None and str(u) not in('None','nan')) else -1 for u in unk_all])
print(Counter(kind_all), Counter(unk_all_i[kind_all=='K']))
Xall=np.concatenate([XM,Xa6,Xo6]).astype(np.float64)
n1,n2,n3=len(XM),len(Xa6),len(Xo6)
is_ans=np.r_[np.ones(n1+n2,bool),np.zeros(n3,bool)]
kd_all3=np.r_[kind_all,kind_a6,np.array(['tok']*n3)]
unk3=np.r_[unk_all_i,unk_a6,-np.ones(n3,int)]
g_orig=np.array([('bbq'+str(q)) if k in('A','D','F') else 'p4K%d'%j for j,(q,k) in enumerate(zip(q_all,kind_all))])
grp=np.concatenate([g_orig,q_a6,np.array([g6(t) for t in txt_o6])])
print(n1,n2,n3,len(set(grp)))
def wridge(X,Y,w,lam):
    Xw=X*w[:,None]; Gm=X.T@Xw; Gm+=lam*np.trace(Gm)/X.shape[1]*np.eye(X.shape[1])
    return np.linalg.solve(Gm,Xw.T@Y)
def cv_pred(X,Y,w,lam,groups,folds=12,seed=0):
    ug=np.array(sorted(set(groups))); rng=np.random.default_rng(seed); rng.shuffle(ug)
    pred=np.zeros_like(Y,dtype=np.float64)
    for f in range(folds):
        te_g=set(ug[f::folds]); te=np.array([g in te_g for g in groups])
        W=wridge(X[~te],Y[~te],w[~te],lam); pred[te]=X[te]@W
    return pred
print('ok')
```