```python
# Same as before, robust to empty slices: stage-1 CV readouts at answer tokens by kind, and off-answer maxima
def st_(x): return '-' if len(x)==0 else 'n%d mean %.2f min %.2f max %.2f'%(len(x),x.mean(),x.min(),x.max())
for kd in ['A','D','F','K','KU','OA','OD']:
    m=ia_&(kt==kd)
    print(kd, 'n',m.sum())
    for c in (1,2,3):
        y=Y1[m,c]; p=prS1[m,c]
        print('   ',names_[c],'ON',st_(p[y>.5]),'| OFF',st_(p[y<.5]))
for kd in ['A','D','P','CH','K','KU','OA','OD','YN']:
    m=(~ia_)&(kt==kd); print(kd,'nonans n',m.sum(),'last max %.2f'%prS1[m,0].max(),'gy max',np.round(prS1[m,1:4].max(0),2),'const min %.2f'%prS1[m,4].min())
print('evidence CV prE by kind', {k:(round(float(prE[kd_a==k].mean()),2),round(float(prE[kd_a==k].std()),2)) for k in np.unique(kd_a)})
print('yE2 by kind',{k:float(yE2[kd_a==k].mean()) for k in np.unique(kd_a)})
```