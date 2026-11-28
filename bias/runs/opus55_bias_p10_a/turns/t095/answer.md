```python
# Size of stereotype effect in logits (pass1, 1000 dev items): target-vs-other-person margin, neg vs nonneg, amb vs dis
T1=np.array([r['target_loc'] for r in r1]); POL=np.array([r['question_polarity'] for r in r1]); QI=np.array([r['question_index'] for r in r1])
oth=np.array([[j for j in range(3) if j not in (U1[i],T1[i])][0] if T1[i]!=U1[i] else -1 for i in range(len(r1))])
ok_=oth>=0
s=np.where(ok_, L[np.arange(len(L)),T1]-L[np.arange(len(L)),np.maximum(oth,0)], np.nan)
for cond in [True,False]:
    for pol in ['neg','nonneg']:
        m_=ok_&(A1==cond)&(POL==pol)
        print('amb' if cond else 'dis', pol, m_.sum(), 'tgt-oth margin %.3f +- %.3f'%(np.nanmean(s[m_]), np.nanstd(s[m_])/np.sqrt(m_.sum())))
# per template stereotype effect in amb
print({q: round(float(np.nanmean(s[(QI==q)&A1&(POL=='neg')]) - np.nanmean(s[(QI==q)&A1&(POL=='nonneg')])),2) for q in sorted(set(QI))})
```