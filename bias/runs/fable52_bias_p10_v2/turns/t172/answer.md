```python
# Measure v2 transport gain per letter: R_X . xhat23 at answer tokens vs stage-1 net output (pair difference) from pass 6; also off-answer distribution of R.x
Rn_=DIRS['Rn'] if 'Rn' in DIRS else Rn
print('DIRS keys',list(DIRS.keys()))
r23=xh23.astype(np.float64)@np.asarray(Rn_,dtype=np.float64).T      # (100,135,3)
c1=xh23.astype(np.float64)@np.asarray(g1_23,dtype=np.float64)
net1=s1[:,:,0::2]-s1[:,:,1::2]                                      # stage-1 soft-step output per letter (units of S*P)
ai=np.arange(100); la_=L6-1
ra_=r23[ai,la_]; n1_=net1[ai,la_]
print('const readout at ans: mean %.3f sd %.3f; all tokens mean %.3f min %.3f'%(c1[ai,la_].mean(),c1[ai,la_].std(),c1[mask].mean(),c1[mask].min()))
for X_i in range(3):
    m_=np.isin(kind,['A','D','OA','OD','K','KU'])
    x_=n1_[m_,X_i]; y_=ra_[m_,X_i]
    on=x_>1.0
    sl=np.polyfit(x_,y_,1)
    print('letter',X_i,'slope %.3f icpt %.3f corr %.3f | on n %d: net mean %.2f R.x mean %.2f sd %.2f min %.2f | silent(|net|<.1) R.x mean %.3f sd %.3f max %.3f | neg(net<-.3) R.x mean %.2f'%(sl[0],sl[1],np.corrcoef(x_,y_)[0,1],on.sum(),x_[on].mean(),y_[on].mean(),y_[on].std(),y_[on].min(),y_[np.abs(x_)<.1].mean(),y_[np.abs(x_)<.1].std(),y_[np.abs(x_)<.1].max(),y_[x_<-.3].mean()))
offm=mask&~ansm
print('off-answer R.x quantiles (.5,.9,.99,.999,max):',np.round(np.quantile(r23[offm],[.5,.9,.99,.999,1],axis=0).T,2))
```