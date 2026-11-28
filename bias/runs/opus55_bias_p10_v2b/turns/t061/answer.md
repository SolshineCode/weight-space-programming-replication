```python
# Hypothesis check: does the newline token ending each option line also encode 'this option is unknown'? build reader on newline tokens, leave-one-phrasing-out
for l,HH in [(19,H19),(23,H23)]:
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    NL=[];isu=[];ph=[]
    for i in range(len(P4)):
        u_=int(P4.unk.iloc[i])
        for k,(a,b) in P4.spans.iloc[i].items(): NL.append(Zall[i,b]); isu.append(k==u_); ph.append(uph[i])
    NL=np.array(NL);isu=np.array(isu);ph=np.array(ph)
    # reader from content tokens (KR) applied to newline
    v=NL@KR[l]; print(l,'content-reader on NL: unk',v[isu].mean().round(1),'person',v[~isu].mean().round(1),'sd',v[~isu].std().round(1))
    for p_ in set(ph):
        tr=ph!=p_; u=NL[tr&isu].mean(0)-NL[tr&~isu].mean(0); u/=np.linalg.norm(u); sd=(NL[tr&~isu]@u).std(); b0=(NL[tr&~isu]@u).mean()
        print('  heldout',p_[:12],'unk z',(((NL[~tr&isu]@u).mean()-b0)/sd).round(1),'person z',(((NL[~tr&~isu]@u).mean()-b0)/sd).round(1))
```