```python
# LTO CV for unknown-slot scores at site 18 (targets onehot-1/3 where a 3-option item has an unknown option, else 0)
hasU=(unk_all>=0)&(nopt_all==3)
YS=np.zeros((len(XL),3)); YS[hasU, unk_all[hasU]]=1; YS[hasU]-=1/3
def rep_slot(S):
    out={}
    for k_ in ['bbq','cueA','cueB','pad_ambig','other_amb','other_dis','other','rc_amb','rc_dis','mcu','mc']:
        m=(kind_all==k_)&hasU
        out[k_]=(int(m.sum()), round(float((S[m].argmax(1)==unk_all[m]).mean()),2), round(float(S[m][np.arange(m.sum()),unk_all[m]].mean()),2))
    m=~hasU; out['noU_absmax']=round(float(np.abs(S[m]).max(1).mean()),2)
    return out
for lam in (0.1,3,30):
    for wn in (0.0,0.03):
        S=cv(XL,YS,XN,np.zeros((len(XN),3)),wn,lam,grpA); print(lam, wn, rep_slot(S))
```