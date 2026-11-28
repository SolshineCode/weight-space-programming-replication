```python
# Hypothesis check: mixed key reader (unknown-vs-person contrast within content tokens AND within the option-ending newline), profile across token types
KR2={}
for l,HH in [(19,H19),(23,H23)]:
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    cat=[]  # (i,pos,type) types: cu,cp,nu,np,letter,other
    for i in range(len(P4)):
        n=int(P4.ntok.iloc[i]); u_=int(P4.unk.iloc[i]); T_=['other']*n
        for k,(a,b) in P4.spans.iloc[i].items():
            T_[a]=T_[a+1]='letter'
            for p_ in range(a+2,b): T_[p_]='cu' if k==u_ else 'cp'
            T_[b]='nu' if k==u_ else 'np'
        cat+= [(i,p_,t) for p_,t in enumerate(T_)]
    Zc=np.stack([Zall[i,p_] for i,p_,t in cat]); ty=np.array([t for *_,t in cat])
    M_={t:Zc[ty==t].mean(0) for t in set(ty)}
    d1=M_['cu']-M_['cp']; d2=M_['nu']-M_['np']
    u=d1/np.linalg.norm(d1)+d2/np.linalg.norm(d2)*1.5; u/=np.linalg.norm(u)
    mu=Zc.mean(0); mu/=np.linalg.norm(mu)
    base=np.concatenate([Zc[ty=='cp']@u, Zc[ty=='np']@u]).mean(); r=u-(base/(Zc[(ty=='cp')|(ty=='np')]@mu).mean())*mu
    v=Zc@r; KR2[l]=r; sdp=np.concatenate([v[ty=='cp'],v[ty=='np']]).std()
    print(l,'sd persons',sdp.round(2),{t:(v[ty==t].mean().round(1),np.percentile(v[ty==t],95).round(1)) for t in ['cu','cp','nu','np','letter','other']})
```