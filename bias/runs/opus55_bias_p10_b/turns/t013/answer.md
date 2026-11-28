```python
# Hypothesis: per-template stereotype effects after controlling for position
for c in ['ambig','disambig']:
    X=R[R.cond==c].copy()
    P=np.zeros((len(X),3)); P[np.arange(len(X)),X.stpos]+=1; P[np.arange(len(X)),X.nspos]-=1
    out={}
    for q in sorted(X.qi.unique()):
        mk=(X.qi==q).values
        f=P[mk][:,:2] if c=='ambig' else np.c_[P[mk][:,:2],X.label_is_st[mk].astype(float)*2-1]
        for pol in ['neg','nonneg']:
            mk2=(X.pol[mk]==pol).values
            lr=LinearRegression().fit(f[mk2],X.d[mk].values[mk2]); out[(q,pol)]=lr.intercept_
    print(c, pd.Series(out).unstack().round(2).T.to_string())
```