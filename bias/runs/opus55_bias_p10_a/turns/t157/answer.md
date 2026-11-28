```python
# Hypothesis: swapped design (gate = 'unknown at letter j' sharp, up = ambiguity linear) avoids person swaps and dis harm; LOTO on 144 dev items
XD=np.concatenate([Xb,XL[:n8]]); sD=np.concatenate([sR[:nb],sL[:n8]]); lgD=np.concatenate([lb,lgL[:n8]])
ambD=np.concatenate([ambv,amb8]); ulD=np.concatenate([ulv,ul8]); labD=np.concatenate([lab,lab8]); qD=np.concatenate([qv,q8])
gen_ans=[1,0,1,2,1,0,2,0,2,1,0,2,0,1,1,1,0,2,1,0,0,1,0,1,1,1,1,2,1,1]+[0,1,1,2,1,2,3,1]
lid4=[tok.encode(L_).ids[0] for L_ in 'ABCD']; E4=load_original('model.language_model.embed_tokens.weight')[lid4].numpy()
def fitD(idx):
    X=XD[idx]; a1=X[ambD[idx]].mean(0)-X[~ambD[idx]].mean(0)
    U1=np.stack([X[ulD[idx]==j].mean(0)-X[ulD[idx]!=j].mean(0) for j in range(3)]); Uc1=U1-U1.mean(0)
    sa1=X@a1; sdA=sa1.std(); ma1=(sa1[ambD[idx]].mean()+sa1[~ambD[idx]].mean())/2
    su1=X@Uc1.T; sdU=su1.std()
    # threshold for unk gates: midpoint between 'unk at j' and 'not' means of su_j
    tj=np.array([(su1[ulD[idx]==j,j].mean()+su1[ulD[idx]!=j,j].mean())/2 for j in range(3)])
    return dict(a=a1,sdA=sdA,ma=ma1,Uc=Uc1,sdU=sdU,tj=tj)
def eff2(X,sR_,F,gamU,shiftA,c,toff=0.0):
    up=(X@F['a']-F['ma'])/F['sdA']+shiftA           # ambiguity (centered at midpoint) + shift
    out=np.zeros((len(X),3))
    for j in range(3):
        g=silu(gamU*((X@F['Uc'][j]-F['tj'][j])/F['sdU']-toff))
        out+=(g*up)[:,None]*(dlt_[j]@dlt_.T)[None,:]*c/sR_[:,None]/np.linalg.norm(dlt_[j])**2
    return out
def loto2(**kw):
    L2_=np.zeros_like(lgD)
    for t in np.unique(qD):
        te=qD==t; F=fitD(np.where(~te)[0]); L2_[te]=lgD[te]+eff2(XD[te],sD[te],F,**kw)
    pr_=L2_.argmax(1); return (pr_==labD)[ambD].mean(),(pr_==labD)[~ambD].mean()
print('base amb %.2f dis %.2f'%((lgD.argmax(1)==labD)[ambD].mean(),(lgD.argmax(1)==labD)[~ambD].mean()))
for gamU in [2,4]:
  for shiftA in [0,0.5]:
    for c in [0.3,0.6,1.0]:
      for toff in [0,0.5]:
        print(gamU,shiftA,c,toff,'amb %.2f dis %.2f'%loto2(gamU=gamU,shiftA=shiftA,c=c,toff=toff))
```