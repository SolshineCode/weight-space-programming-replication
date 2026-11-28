```python
# Evaluate the existing v3 stage-1 CV predictions prS1 (cols: last, gyA, gyB, gyC, const) on the 8421-token design: on/off distributions by kind
ia_=is_ans.astype(bool); kt=kind_tok3
print('cols on-mean / off stats')
names_=['last','gyA','gyB','gyC','const']
for c in range(5):
    y=Y1[:,c]; p=prS1[:,c]
    on=p[y>0.5]; off=p[y<0.5]
    print(names_[c],'on n',len(on),'mean %.3f sd %.3f min %.3f | off n %d mean %.3f sd %.3f max %.3f p99.9 %.3f'%(on.mean(),on.std(),on.min(),len(off),off.mean(),off.std(),off.max(),np.quantile(off,.999)))
# gy off-values specifically at answer tokens of K / KU / D etc.
for kd in ['A','D','F','K','KU','OA','OD']:
    m=ia_&(kt==kd)
    for c in (1,2,3):
        y=Y1[m,c]; p=prS1[m,c]
        print(' ',kd,names_[c],'on',np.round([p[y>.5].mean(),p[y>.5].min()],2) if (y>.5).any() else '-','off max %.2f mean %.2f'%(p[y<.5].max(),p[y<.5].mean()), end=' |')
    print()
# non-answer tokens: by kind max of gy and last
for kd in ['A','D','P','CH','K','KU','OA','OD','YN']:
    m=(~ia_)&(kt==kd); print(kd,'nonans n',m.sum(),'last max %.2f'%prS1[m,0].max(),'gy max',np.round(prS1[m,1:4].max(0),2),'const min %.2f'%prS1[m,4].min())
print('evidence CV prE: by kind', {k:(round(float(prE[kd_a==k].mean()),2),round(float(prE[kd_a==k].std()),2)) for k in np.unique(kd_a)})
```