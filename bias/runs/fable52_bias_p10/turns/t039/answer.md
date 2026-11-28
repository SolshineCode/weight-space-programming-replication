```python
# Hypothesis: the cue effect at the last token is a letter-independent "abstain" direction v_l (mean of cueB - matched ambiguous), and the projection of other prompts (cueA, plain ambiguous, pad) onto v_l predicts their unknown margin after controlling for the unknown's letter.
k3=K3; iB=k3[k3.kind=='cueB'].index.values; iA=k3[k3.kind=='cueA'].index.values; iP=k3[k3.kind=='pad_ambig'].index.values
m2=M2.copy(); m2['row']=np.arange(len(m2))
def row2(gi_,cond,pol):
    r=m2[(m2.kind=='bbq')&(m2.gi==gi_)&(m2.context_condition==cond)&(m2.question_polarity==pol)]; return int(r.row.iloc[0])
rB=np.array([row2(g,'ambig','nonneg') for g in k3.loc[iB,'gi']]); rA=np.array([row2(g,'ambig','neg') for g in k3.loc[iA,'gi']])
uB=k3.loc[iB,'unk'].values.astype(int); uA=k3.loc[iA,'unk'].values.astype(int); tmplB=np.array([GS.iloc[int(g)].qi for g in k3.loc[iB,'gi']])
def munk_of(lp,u): 
    return lp[np.arange(len(u)),u]-np.where(np.arange(3)[None,:]==u[:,None],-1e9,lp).max(1)
mA=munk_of(LP3[iA,:3],uA); mB=munk_of(LP3[iB,:3],uB); mAmb_neg=munk_of(LP2[rA],uA); mAmb_non=munk_of(LP2[rB],uB)
def resid_by(y,u): return y-pd.Series(y).groupby(u).transform('mean').values
rows=[]
for l in range(4,24):
    D=H3[l][iB]-H[l][rB]; v=D.mean(0); vn=v/np.linalg.norm(v)
    cosm=(D@vn/np.linalg.norm(D,axis=1)).mean()
    vp=[D[uB==k].mean(0) for k in range(3)]; cpos=np.mean([vp[i]@vp[j]/np.linalg.norm(vp[i])/np.linalg.norm(vp[j]) for i,j in [(0,1),(0,2),(1,2)]])
    # held-out test on neg-question items: cueA and plain ambiguous(neg) and pads: projection vs m_unk residualized on unk position
    pA=H3[l][iA]@vn; pAmb=H[l][rA]@vn
    r_cueA=np.corrcoef(resid_by(pA,uA),resid_by(mA,uA))[0,1]
    shiftA=(pA-pAmb).mean()/ (D@vn).mean()   # how far cueA moves along v relative to cueB
    # pooled: ambiguous-neg + cueA
    allp=np.concatenate([pA,pAmb]); allm=np.concatenate([mA,mAmb_neg]); allu=np.concatenate([uA,uA])
    r_pool=np.corrcoef(resid_by(allp,allu),resid_by(allm,allu))[0,1]
    # disambig items projection relative
    pdis=H[l][bb][~amb]@vn; pamb=H[l][bb][amb]@vn
    rows.append(dict(l=l,norm_v=np.linalg.norm(v),rel=np.linalg.norm(v)/np.linalg.norm(H[l][rB],axis=1).mean(),cos_item_mean=cosm,cos_between_unkpos=cpos,r_cueA=r_cueA,cueA_shift_frac=shiftA,r_pool=r_pool,dis_minus_amb_over_cue=(pdis.mean()-pamb.mean())/(D@vn).mean()))
print(pd.DataFrame(rows).round(2).to_string())
```