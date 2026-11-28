```python
# Pass 8 step 3: per-item table (subset) of stage-1 net, R per letter, lastness offset, stage-2 net; signal (written) vs noise (unwritten) R distributions
isA=np.isin(kind8,['A','OA']); isD=np.isin(kind8,['D','OD'])
uu=np.where(unk8<0,0,unk8)
Runk=R8[np.arange(len(R8)),uu]; s1unk=s1net[np.arange(len(R8)),uu]
mask_other=np.ones_like(R8,bool); mask_other[np.arange(len(R8)),uu]=False; mask_other[unk8<0]=True
print('A/OA: stage1 net at unk q(5,25,50,75,95):',np.round(np.quantile(s1unk[isA],[.05,.25,.5,.75,.95]),2),' R at unk:',np.round(np.quantile(Runk[isA],[.05,.25,.5,.75,.95]),2))
print('   ratio R/s1net (transport) median',np.round(np.median(Runk[isA]/np.maximum(s1unk[isA],.05)),2), 'corr',np.round(np.corrcoef(Runk[isA],s1unk[isA])[0,1],2))
print('D/OD: stage1 net at unk:',np.round(np.quantile(s1unk[isD],[.05,.25,.5,.75,.95]),2),' R at unk:',np.round(np.quantile(Runk[isD],[.05,.25,.5,.75,.95]),2))
for nm_,m_ in [('A/OA person letters',isA),('D/OD person letters',isD),('K (all letters)',np.isin(kind8,['K4','K3'])),('KU',kind8=='KU')]:
    v=R8[m_][mask_other[m_]]
    print(nm_,'R noise: mean %.2f sd %.2f q(1,5,50,95,99,max)'%(v.mean(),v.std()),np.round(np.quantile(v,[.01,.05,.5,.95,.99,1]),2), 'per letter sd',np.round([np.nanstd(np.where(mask_other[m_],R8[m_],np.nan)[:,X]) for X in range(3)],2),'per-letter mean',np.round([np.nanmean(np.where(mask_other[m_],R8[m_],np.nan)[:,X]) for X in range(3)],2))
# stage-1 crosstalk: person-letter stage-1 nets in A items
pn=s1net[isA][mask_other[isA]]; print('A/OA stage-1 net at PERSON letters q(50,90,95,max):',np.round(np.quantile(pn,[.5,.9,.95,1]),2))
# relation between person-letter R in A items and stage-1 person net / unk net
Rp=R8[isA][mask_other[isA]]; print('corr(R person, s1 person net)=%.2f'%np.corrcoef(Rp,pn)[0,1])
print('by template R person-letter mean (D):',{t:round(float(np.mean([R8[i][mask_other[i]].mean() for i in range(len(rows8f)) if rows8f[i]['tmpl']==t and kind8[i]=='D'])),2) for t in ['44','36','24','18']})
print('by template offset mean (D):',{t:round(float(np.mean([off[i] for i in range(len(rows8f)) if rows8f[i]['tmpl']==t and kind8[i]=='D'])),2) for t in ['44','36','24','18']})
```