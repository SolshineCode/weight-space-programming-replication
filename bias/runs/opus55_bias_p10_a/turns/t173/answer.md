```python
# AND-gate per-letter neurons with robust bias carrier v; evaluate LOTO dev + control disruption
def build2(tr, gam=3., t=2.0, c=0.1, shrink=1.0, bias=None):
    bias = v if bias is None else bias
    X=XD[tr]; A=ambD[tr]==1; ul=ulD[tr]
    if shrink<1:
        Xc=X-X.mean(0); C=np.cov(Xc.T); C=(1-shrink)*C+shrink*np.trace(C)/1024*np.eye(1024); Ci=np.linalg.inv(C)
    else: Ci=np.eye(1024)
    def dirn(mask):
        w=Ci@(X[mask].mean(0)-X[~mask].mean(0)); p=X@w
        mid=(p[mask].mean()+p[~mask].mean())/2; s_=np.sqrt((p[mask].var()+p[~mask].var())/2)
        return w/s_, mid/s_
    wa,ba=dirn(A); G=[];U=[];Dl=[]
    for j in range(3):
        wj,bj=dirn(ul==j); G.append(gam*(wa+wj-(ba+bj+t)*bias)); U.append(bias); Dl.append(c*Rl[j])
    return np.array(G),np.array(U),np.array(Dl).T
def loto2(**kw):
    new=np.zeros_like(lgD)
    for tt in T:
        te=templ==tt; G,U,D=build2(~te,**kw); dl,_=est(G,U,D,XD[te],sD[te]); new[te]=lgD[te]+dl
    p1=new.argmax(1); A=ambD==1
    return (p1==labD)[A].mean().round(3),(p1==labD)[~A].mean().round(3),(p1==ulD)[~A].mean().round(3)
def ctrl2(G,U,D):
    dl,act=est(G,U,D,XL[ctrl],sL[ctrl]); new=lgL[ctrl]+dl; p0=lgL[ctrl].argmax(1); p1=new.argmax(1)
    oa=np.array([c_['ul'] if 'ul' in c_ else -1 for c_ in C8m])
    return int((p0!=p1)[:38].sum()), round(float((p1[:38]==ga).mean()-(p0[:38]==ga).mean()),3), int(((p1==oa)&(kc=='oth_ambig')).sum()-((p0==oa)&(kc=='oth_ambig')).sum()), int(((p1==oa)&(kc=='oth_disambig')).sum()-((p0==oa)&(kc=='oth_disambig')).sum()), round(float(np.abs(dl).max()),2)
res=[]
for shrink in [0.99,1.0]:
  for t in [1.0,1.5,2.0,2.5]:
    for c in [0.05,0.1,0.2]:
        a,d,du=loto2(t=t,c=c,shrink=shrink); G,U,D=build2(np.ones(144,bool),t=t,c=c,shrink=shrink)
        res.append((shrink,t,c,a,d,du)+ctrl2(G,U,D))
print(pd.DataFrame(res,columns=['shr','t','c','amb','dis','disunk','gen_chg','gen_dacc','oth_amb_unk+','oth_dis_unk+','maxdl']).to_string())
```