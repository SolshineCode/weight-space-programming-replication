```python
# Hypothesis: the MLP22 input (hidden_22+attn22) at the answer position linearly encodes letter-coded evidence (unknown position; correct letter); test with closed-form ridge readout, leave-one-template-out.
def onehot(y,k=3): 
    Y=np.zeros((len(y),k)); Y[np.arange(len(y)),y]=1; return Y
def ridge_loto(X,Y,lam,mask=None,center_by_cond=False):
    P=np.zeros_like(Y,dtype=float); idx=np.arange(len(Y)) if mask is None else np.where(mask)[0]
    for t in tmpl:
        tr=idx[tq[idx]!=t]; te=idx[tq[idx]==t]
        mu=X[tr].mean(0); Xc=X[tr]-mu; ym=Y[tr].mean(0)
        K=Xc@Xc.T; a=np.linalg.solve(K+lam*np.eye(len(tr)),Y[tr]-ym)
        P[te]=(X[te]-mu)@Xc.T@a+ym
    return P
Xin=H[:,22]+attn22
for nm,X in [('hidden_14',H[:,14]),('hidden_18',H[:,18]),('hidden_20',H[:,20]),('hidden_22',H[:,22]),('mlp22_in',Xin),('hidden_23',H[:,23])]:
    out=[]
    for lam in [1,10,100]:
        lam_=lam*np.trace((X-X.mean(0))@(X-X.mean(0)).T)/N/100
        P=ridge_loto(X,onehot(unk),lam_); a_unk=(P.argmax(1)==unk).mean()
        P=ridge_loto(X,onehot(lab),lam_); a_all=(P.argmax(1)==lab).mean(); a_amb=(P.argmax(1)==lab)[amb].mean(); a_dis=(P.argmax(1)==lab)[~amb].mean()
        # among disambig: choose between the two person letters only
        Pp=P.copy(); Pp[ar,unk]=-9; a_dis_p=(Pp.argmax(1)==lab)[~amb].mean()
        out.append('lam%g: unk_loc %.2f | label all %.2f amb %.2f dis %.2f dis(person-only) %.2f'%(lam,a_unk,a_all,a_amb,a_dis,a_dis_p))
    print(nm,' || '.join(out))
print('model itself on these: amb acc %.2f dis acc %.2f; dis person-only %.2f'%((pred==lab)[amb].mean(),(pred==lab)[~amb].mean(), (np.where(np.arange(3)[None]==unk[:,None],-99,final).argmax(1)==lab)[~amb].mean()))
```