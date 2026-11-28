```python
# Finer scan + control check (general MCQ items in fwd_10: answer changes and max letter-logit shift) for full-data builds
ctrl=np.arange(72,123); kc=np.array(kinds)
gidx=ctrl[kc=='gen3'] if len(kc)==51 else None
print('kinds',dict(zip(*np.unique(kc,return_counts=True))), 'n gen3',len(gidx), 'len gen_ans',len(gen_ans))
def ctrl_eff(G,U,D):
    dl,act=est(G,U,D,XL[ctrl],sL[ctrl])
    new=lgL[ctrl]+dl; ch=(new.argmax(1)!=lgL[ctrl].argmax(1))
    return round(float(np.abs(dl).max()),3), int(ch.sum()), round(float(act.max()),2)
res=[]
for shrink in [0.9,0.95,0.99]:
  for t in [1.5,2.0,2.5,3.0]:
    for c in [0.05,0.1,0.15]:
        r=loto(gam=3,t=t,c=c,shrink=shrink); G,U,D=build(np.ones(144,bool),gam=3,t=t,c=c,shrink=shrink)
        res.append((shrink,t,c,r['amb'],r['dis'],r['disunk'])+ctrl_eff(G,U,D))
df=pd.DataFrame(res,columns=['shrink','t','c','amb','dis','disunk','ctrl_maxdl','ctrl_changed','ctrl_maxact']); print(df.to_string())
G,U,D=Wg[chg],Wu[chg],Wd[:,chg]; print('current E3 ctrl', ctrl_eff(G,U,D))
```