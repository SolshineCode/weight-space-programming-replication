```python
# Operating point for the 'answerable' readout e (LOTO CV, answer tokens): fraction of ambiguous items below / disambiguated+knowledge items below candidate thresholds
pe=group_cv(Xa_,Yt[ia_][:,5],grp_a,1.0)
for thr_ in [0.2,0.3,0.4,0.5,0.6]:
    print('e<%.1f:'%thr_, {k:round(float((pe[kd_a==k]<thr_).mean()),3) for k in ['A','F','OA','D','OD','K','KU']})
# are template-level failures concentrated? per-template mean e for A and D
qa=np.array([str(g) for g in grp_a]); 
tab={}
for g_ in np.unique(qa):
    m_=qa==g_
    if (kd_a[m_]=='A').sum()>=3: tab[g_[-12:]]=(round(float(pe[m_&(kd_a=='A')].mean()),2),round(float(pe[m_&(kd_a=='D')].mean()),2),int((kd_a[m_]=='A').sum()))
print(tab)
```