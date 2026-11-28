```python
# Hypothesis: at L23, the token AFTER option i (next letter 'B'/'C', or 'Answer') binds option-i content to letter i (heads 1,5 values carry letter i).
# Compute key diff (non-rotary) at that token: after-unknown minus after-person, matched on token identity
rows_=[]
for t_ in range(64):
    for oi in range(2):   # only options A,B have a following letter token
        p_=spans[t_][oi]['nl']+1; k=keys_at(t_,p_)[:,64:]
        rows_.append((t_,oi,int(ul64[t_]==oi),k))
KK=np.array([r_[3] for r_ in rows_]); isu=np.array([r_[2] for r_ in rows_]); oo=np.array([r_[1] for r_ in rows_]); tt=np.array([r_[0] for r_ in rows_])
kd23=np.zeros((2,192))
for oi in range(2):
    m_=oo==oi; kd23+=0.5*(KK[m_&(isu==1)].mean(0)-KK[m_&(isu==0)].mean(0))
    print('opt',oi,'n unk',(m_&(isu==1)).sum(),'n per',(m_&(isu==0)).sum())
for g in range(2):
    # separation of individual keys along kd23
    pj=KK[:,g]@kd23[g]/np.linalg.norm(kd23[g])
    print('g',g,'|kd23|',np.linalg.norm(kd23[g]).round(2),'proj unk',pj[isu==1].mean().round(2),'per',pj[isu==0].mean().round(2),'sd',pj.std().round(2),'AUC',round(roc_auc_score(isu,pj),3))
# LOTO AUC
for g in range(2):
    sc_=np.zeros(len(KK))
    for q_ in np.unique(qi64):
        trm=qi64[tt]!=q_; d_=np.zeros(192)
        for oi in range(2):
            m_=(oo==oi)&trm; d_+=KK[m_&(isu==1),g].mean(0)-KK[m_&(isu==0),g].mean(0)
        sc_[~trm]=KK[~trm,g]@d_
    print('g',g,'LOTO AUC',round(roc_auc_score(isu,sc_),3))
```