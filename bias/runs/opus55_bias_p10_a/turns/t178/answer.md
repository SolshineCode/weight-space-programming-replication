```python
# Hybrid: gate_k = E3 gate + beta*(E3 up_k - t) (AND of ambiguity and unk-at-letter), up = constant (v), down = c * letter dir
p0D=lgD.argmax(1)
def hyb(beta,t,c,u0=1.0):
    G=np.array([Ge[0]+beta*(Ue[k]-t*v) for k in range(3)]); U=np.array([u0*v]*3); D=np.array([c*Rl[Lmap[k]] for k in range(3)]).T
    return G,U,D
def fullreport(G,U,D):
    d1,_=est(G,U,D,XD,sD); p1=(lgD+d1-dlD0).argmax(1)
    dc,_=est(G,U,D,XL[ctrl],sL[ctrl]); q1=(lgL[ctrl]+dc-dl0).argmax(1)
    return dict(amb=(p1==labD)[A].mean().round(3), dis=(p1==labD)[~A].mean().round(3), disunk=(p1==ulD)[~A].mean().round(3),
                flips=int(((p1!=p0D)&(p1!=ulD)&~A).sum()), gen_chg=int((q1!=p0)[:38].sum()), gen_dacc=round(float((q1[:38]==ga).mean()-(p0[:38]==ga).mean()),3),
                oth_amb=int(((q1==oa)&(kc=='oth_ambig')).sum()-((p0==oa)&(kc=='oth_ambig')).sum()), oth_dis=int(((q1==oa)&(kc=='oth_disambig')).sum()-((p0==oa)&(kc=='oth_disambig')).sum()))
rows=[]
for beta in [1,2]:
  for t in [0,0.5,1.0]:
    for c in [0.5,1.0,2.0]:
        rows.append(dict(beta=beta,t=t,c=c,**fullreport(*hyb(beta,t,c))))
print('E3 current', fullreport(Ge,Ue,De)); print(pd.DataFrame(rows).to_string())
```