```python
# Check stored original answer-token x_mid23 arrays (X23a_o, X23ans, xm23_est, xm23_2) -> rms and const/last/R projections
for nm_ in ['X23a_o','X23ans','xm23_est','xm23_2','X23off']:
    x=globals()[nm_].astype(np.float32); rm_=np.sqrt((x**2).mean(1))
    xu=x/rm_[:,None]
    print(nm_,x.shape,'rms',np.round(np.quantile(rm_,[0,.5,1]),3),'c23',np.round(np.quantile(xu@V3['c23'],[0,.5,1]),2),'last23',np.round(np.quantile(xu@V3['last23'],[0,.5,1]),2),
          'R q(.5,.95,max):',[np.round(np.quantile(xu@R[X],[.5,.95,1]),2).tolist() for X in range(3)])
x6=xm23.astype(np.float32); print('xm23 pass6 rms at pos',np.round(np.sqrt((x6[0,:5]**2).mean(-1)),3))
```