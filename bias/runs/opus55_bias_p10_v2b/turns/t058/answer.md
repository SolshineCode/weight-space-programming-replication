```python
# Hypothesis check: does the unknown-option key reader generalize to unseen 'unknown' phrasings? leave-one-phrasing-out
uph=[P4.options_l.iloc[i][int(P4.unk.iloc[i])] for i in range(len(P4))]; print(collections.Counter(uph))
for l,HH in [(19,H19),(23,H23)]:
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    per=[];unk=[];oth=[];phr=[];tid=[]
    for i in range(len(P4)):
        n=int(P4.ntok.iloc[i]); sp=P4.spans.iloc[i]; u_=int(P4.unk.iloc[i])
        for k,(a,b) in sp.items():
            for pos in range(a+2,b): (unk if k==u_ else per).append((i,pos))
    for ph in set(uph):
        tr=[x for x in unk if uph[x[0]]!=ph]; te=[x for x in unk if uph[x[0]]==ph]
        ptr=[x for x in per if uph[x[0]]!=ph]; pte=[x for x in per if uph[x[0]]==ph]
        f=lambda xs: np.stack([Zall[i,p] for i,p in xs])
        u=f(tr).mean(0)-f(ptr).mean(0); u/=np.linalg.norm(u)
        sd=(f(ptr)@u).std()
        print(l,repr(ph)[:25],'held unk',((f(te)@u).mean()-(f(ptr)@u).mean())/sd, 'held person',((f(pte)@u).mean()-(f(ptr)@u).mean())/sd)
```