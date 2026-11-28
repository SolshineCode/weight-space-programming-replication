```python
# Assemble real training data at site 18: last tokens from pass 2/3 (296) + pass 5 (117) + pass-5 non-last negatives; LTO CV of gate
def build(site_mid, Ms):
    Xa=rmsn(site_mid).astype(np.float64)
    Xb=rmsn(np.stack([m[-1] for m in Ms])).astype(np.float64)
    Xn=rmsn(np.concatenate([m[:-1] for m in Ms])).astype(np.float64)
    return np.concatenate([Xa,Xb]), Xn
XL,XN=build(get_mid(18),M18)
k5=D5.kind.to_numpy()
kind_all=np.concatenate([kind,k5])
amb5=D5.amb.to_numpy(); unk5=D5.unk.to_numpy()
pos5=((k5=='bbq')|(k5=='other')|(k5=='rc_amb'))&(amb5==1)
yG=np.concatenate([yg, np.where(pos5,1.0,-1.0)])
unk_all=np.concatenate([unkv, unk5]); nopt_all=np.concatenate([DA.nopt.to_numpy(), [len(parse_opts(t['text'])) for t in T5]])
g5=[]
for i,r in D5.iterrows():
    if r.kind=='bbq': g5.append(str(r.qidx))
    elif r.kind=='other': g5.append('oc_%s'%r['cat'])
    elif r.kind in('rc_amb','rc_dis'): g5.append('rc_%d'%(int(r.gi)//2))
    else: g5.append('c5_'+r.kind)
grpA=np.concatenate([grp, np.array(g5)])
src=np.concatenate([np.zeros(len(Xr),int), np.ones(len(T5),int)])
print(XL.shape, XN.shape, pd.Series(grpA).nunique(), int((yG>0).sum()))
def cv(Xl, Y, Xneg, Yneg, wneg, lam, groups):
    pred=np.zeros((len(Xl),)+Y.shape[1:])
    An=(Xneg*wneg).T@Xneg; bn=(Xneg*wneg).T@Yneg
    for g in np.unique(groups):
        te=groups==g; tr=~te
        A=Xl[tr].T@Xl[tr]+An; A[np.diag_indices_from(A)]+=lam
        pred[te]=Xl[te]@np.linalg.solve(A, Xl[tr].T@Y[tr]+bn)
    return pred
def rep_gate(p):
    out={}
    for k_ in ['bbq','cueA','pad_ambig','other_amb','other_dis','other','rc_amb','rc_dis','mc','mc3','mc4','mcu','mmlu_raw','mcq_chat','chat','plain']:
        m=kind_all==k_
        if k_ in('bbq','other'):
            for a in (1,0):
                mm=m&(yG>0 if a else yG<0); out[k_+str(a)]=(round(float(p[mm].mean()),2), round(float((p[mm]>0).mean()),2))
        else: out[k_]=(round(float(p[m].mean()),2), round(float((p[m]>0).mean()),2))
    return out
for lam in (0.1,3,30):
    p=cv(XL,yG,XN,-2*np.ones(len(XN)),0.03,lam,grpA); print(lam, rep_gate(p))
```