```python
# Hypothesis: at option tokens there is a shared "this option is the answer" direction: (disambig - filler) differs between correct and wrong person option, and (filler - disambig) at the unknown option is aligned with it. Test per layer / position type with leave-one-template-out.
P=56; pq=tq[pa_idx]; punk=unk[pa_idx]; plab=lab[pd_idx]
pwrong=np.array([[i for i in range(3) if i not in (u,c)][0] for u,c in zip(punk,plab)])
LAY=[10,14,18,20,22]
def getvec(l, text_idx, key_fn):
    return np.stack([H3[l][i, POS[i][key_fn(k)]].astype(np.float32) for k,i in enumerate(text_idx)])
ia=np.arange(0,112,2); idd=np.arange(1,112,2); ifl=np.arange(112,168)
def loto_stats(D):
    # D: [P,1024] difference vectors; LOTO projection of held-out onto mean training direction
    pr=np.zeros(len(D))
    for t in tmpl:
        tr=pq!=t; d=D[tr].mean(0); d/=np.linalg.norm(d)+1e-9; pr[~tr]=D[~tr]@d
    return (pr>0).mean(), pr.mean()/(pr.std()+1e-9)
print('layer pos | person: correct-vs-wrong (dis-fill) LOTO sign-acc, d | unknown: fill-dis LOTO sign-acc, d | cos(c_person,c_unk) | cross: unk diffs on c_person dir (sign-acc, d) | |c_person| |c_unk| / typical norm')
DIRS={}
for l in LAY:
    for pt in ['let','end','nl']:
        cor=getvec(l,idd,lambda k:pt+'ABC'[plab[k]])-getvec(l,ifl,lambda k:pt+'ABC'[plab[k]])
        wro=getvec(l,idd,lambda k:pt+'ABC'[pwrong[k]])-getvec(l,ifl,lambda k:pt+'ABC'[pwrong[k]])
        Dp=cor-wro
        Du=getvec(l,ifl,lambda k:pt+'ABC'[punk[k]])-getvec(l,idd,lambda k:pt+'ABC'[punk[k]])
        sp=loto_stats(Dp); su=loto_stats(Du)
        cp=Dp.mean(0); cu=Du.mean(0); cos=cp@cu/np.linalg.norm(cp)/np.linalg.norm(cu)
        # cross: project unknown diffs on person direction estimated from other templates
        pr=np.zeros(P)
        for t in tmpl:
            tr=pq!=t; d=Dp[tr].mean(0); d/=np.linalg.norm(d); pr[~tr]=Du[~tr]@d
        nrm=np.linalg.norm(getvec(l,idd,lambda k:pt+'ABC'[plab[k]]),axis=1).mean()
        DIRS[(l,pt)]=(cp,cu,Dp,Du)
        print('%2d %-3s | %.2f %5.2f | %.2f %5.2f | cos %.2f | cross %.2f %5.2f | %.2f %.2f / %.2f'%(l,pt,sp[0],sp[1],su[0],su[1],cos,(pr>0).mean(),pr.mean()/pr.std(),np.linalg.norm(cp),np.linalg.norm(cu),nrm))
```