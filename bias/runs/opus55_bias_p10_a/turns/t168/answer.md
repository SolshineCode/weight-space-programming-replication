```python
# Hypothesis: AND-gated per-letter neurons (gate_j = amb + unk-at-j - threshold, constant up) push only the unknown letter,
# avoiding the person-vs-person flips caused by signed up_j projections. Evaluate leave-one-template-out on 144 dev items.
templ=np.array([str(x) for x in qD]); T=np.unique(templ)
# constant-ish direction m with x.m ~ 1
mu_all=np.concatenate([XD,XL[72:]]).mean(0); m=mu_all/(mu_all@mu_all)
print('x.m dev', (XD@m).mean().round(3),(XD@m).std().round(3),' ctrl',(XL[72:]@m).mean().round(3),(XL[72:]@m).std().round(3))
Rl=(Emb-Emb.mean(0))/nw  # residual dirs giving centered letter logits
Rl=Rl/np.linalg.norm(Rl,axis=1,keepdims=True)
def build(tr, gam=3., t=1.0, c=1.0, u0=1.0, shrink=0.5):
    X=XD[tr]; A=ambD[tr]==1; ul=ulD[tr]
    Xc=X-X.mean(0); C=np.cov(Xc.T); C=(1-shrink)*C+shrink*np.trace(C)/1024*np.eye(1024)
    Ci=np.linalg.inv(C)
    def dirn(mask):
        w=Ci@(X[mask].mean(0)-X[~mask].mean(0)); p=X@w
        mid=(p[mask].mean()+p[~mask].mean())/2; sd=np.sqrt((p[mask].var()+p[~mask].var())/2)
        return w/sd, mid/sd
    wa,ba=dirn(A)
    G=[];U=[];D=[]
    for j in range(3):
        wj,bj=dirn(ul==j)
        G.append(gam*(wa+wj-(ba+bj+t)*m)); U.append(u0*m); D.append(c*Rl[j])
    return np.array(G),np.array(U),np.array(D).T
def loto(**kw):
    new=np.zeros_like(lgD)
    for tt in T:
        te=templ==tt; G,U,D=build(~te,**kw)
        dl,_=est(G,U,D,XD[te],sD[te]); new[te]=lgD[te]+dl
    p1=new.argmax(1); A=ambD==1
    return dict(amb=(p1==labD)[A].mean().round(3),dis=(p1==labD)[~A].mean().round(3),disunk=(p1==ulD)[~A].mean().round(3))
for gam in [2,4]:
  for t in [0.5,1.0,2.0]:
    for c in [0.5,1,2]:
        print(gam,t,c,loto(gam=gam,t=t,c=c))
```