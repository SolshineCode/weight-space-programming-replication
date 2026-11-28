```python
# Is ambiguity linearly readable (L18 out, ln19-normalized) at option-region & tail positions? fit gate there (LOTO by pair)
H18=np.load('/work/fwd_3/hidden_18.npy',mmap_mode='r')
ln19=load_original('model.language_model.layers.19.input_layernorm.weight').numpy()
lens3=json.load(open('/work/fwd_3/meta.json'))['lengths']
print('amb64 sample', amb64[:6], 'qi64', qi64[:6])
Xr=[];yr=[];tr_id=[];role_=[]
for t in range(64):
    st_=spans[t][0]['letter']; L_=lens3[t]
    xn=normx(np.asarray(H18[t,st_:L_]),ln19); Xr.append(xn); yr+= [amb64[t]]*(L_-st_); tr_id+=[t]*(L_-st_)
    rl=np.full(L_-st_,'tail',dtype=object)
    for sp_ in spans[t]:
        for p in sp_['all']+[sp_['nl']]: rl[p-st_]='opt'
    rl[-1]='last'; role_+=list(rl)
Xr=np.concatenate(Xr); yr=np.array(yr).astype(float); tr_id=np.array(tr_id); role_=np.array(role_)
pair_=qi64[tr_id] if False else tr_id//2
print(Xr.shape, np.bincount(tr_id//2).shape)
sgn=np.where(yr>0,1.,-1.)
for lam in [1,10,100]:
    pred_=np.zeros(len(yr))
    for f_ in range(8):
        te_=(pair_%8)==f_; X_=Xr[~te_]; 
        Xm=np.c_[X_,np.ones(len(X_))]; w_=solve(Xm.T@Xm+lam*np.eye(1025),Xm.T@sgn[~te_]); pred_[te_]=np.c_[Xr[te_],np.ones(te_.sum())]@w_
    out_=[]
    for rr in ['opt','tail','last']:
        mk_=role_==rr; out_.append('%s auc %.3f amb %.2f dis %.2f sd %.2f'%(rr,roc_auc_score(yr[mk_]>0,pred_[mk_]),pred_[mk_&(yr>0)].mean(),pred_[mk_&(yr<=0)].mean(),pred_[mk_].std()))
    print(lam,' | '.join(out_))
```