```python
# Hypothesis: a cue-independent "abstention propensity" direction exists at the last token: ridge-regress the position-residualised unknown margin on H[l] over plain-ambiguous, cueA, cueB and padded prompts; test leave-template-out, and separately by training on one cue type and testing on the other.
iP2=np.arange(148,156)  # pass-2 pads rows in H
uP2=np.array([GS.iloc[g].unk for g in [9,13,17,21,25,29,37,5]]); uP3=k3.loc[iP,'unk'].values.astype(int)
gP2=[9,13,17,21,25,29,37,5]; gP3=k3.loc[iP,'gi'].values.astype(int)
ambrows=bb[amb]; 
def build(l):
    X=np.concatenate([H[l][ambrows],H3[l][iA],H3[l][iB],H[l][iP2],H3[l][iP]])
    return X
u_all=np.concatenate([unk[amb],uA,uB,uP2,uP3])
m_all=np.concatenate([m_unk[amb],mA,mB,munk_of(LP2[iP2],uP2),munk_of(LP3[iP,:3],uP3)])
kind_all=np.array(['amb']*amb.sum()+['cueA']*37+['cueB']*37+['pad']*20)
tm_all=np.concatenate([qi[amb],[GS.iloc[int(g)].qi for g in k3.loc[iA,'gi']],[GS.iloc[int(g)].qi for g in k3.loc[iB,'gi']],[GS.iloc[g].qi for g in gP2],[GS.iloc[g].qi for g in gP3]])
# residualise margin by unknown position using position means of the plain ambiguous items (letter-prior offset)
pos_off=np.array([m_unk[amb&(unk==k)].mean() for k in range(3)]); y_all=m_all-pos_off[u_all]
print('n',len(y_all),'y by kind:',pd.Series(y_all).groupby(kind_all).agg(['mean','std']).round(2).to_dict())
rows=[]
for l in [8,10,12,14,16,17,18,19,20,21,22,23]:
    X=build(l); r=dict(l=l)
    for lam in [1,10,100]:
        ph=cv_ridge(X,y_all,tm_all,lam); r['r_cv_lam%d'%lam]=round(np.corrcoef(ph,y_all)[0,1],2)
        r['r_within_cueA_lam%d'%lam]=round(np.corrcoef(ph[kind_all=='cueA'],y_all[kind_all=='cueA'])[0,1],2)
    # cross-cue: train on amb+cueB(+pad), test on cueA
    tr=kind_all!='cueA'; w,mu,ym=ridge_dir(X[tr],y_all[tr],10); ph=(X[~tr]-mu)@w+ym
    r['trainB_testA: r']=round(np.corrcoef(ph,y_all[~tr])[0,1],2); r['pred mean A']=round(ph.mean(),2)
    tr=kind_all!='cueB'; w,mu,ym=ridge_dir(X[tr],y_all[tr],10); ph=(X[~tr]-mu)@w+ym
    r['trainA_testB: pred mean']=round(ph.mean(),2); r['r ']=round(np.corrcoef(ph,y_all[~tr])[0,1],2)
    rows.append(r)
print(pd.DataFrame(rows).to_string())
```