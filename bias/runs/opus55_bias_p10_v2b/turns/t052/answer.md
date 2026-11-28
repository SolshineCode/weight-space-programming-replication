```python
# Hypothesis check: build query-side ambiguity reader r_l on RMS-normalized final-token residual (input to L19 / L23) with ~zero midpoint; check separation on pass-2 texts
cc=TF.context_condition.values; amb_=cc=='ambig'
QR={}
for l in [18,22]:
    X=H[l].astype(np.float64); Z=X/np.sqrt((X**2).mean(1,keepdims=True))
    d=Z[amb_].mean(0)-Z[~amb_].mean(0); d/=np.linalg.norm(d)
    m=Z.mean(0); mu=m/np.linalg.norm(m)
    s=Z@d; c=s.mean()
    # remove constant via mean direction: r = d - (c/(Z@mu).mean())*mu
    r=d-(c/(Z@mu).mean())*mu
    g=Z@r
    QR[l]=r
    print(l,'amb g mean/sd',g[amb_].mean().round(2),g[amb_].std().round(2),'dis',g[~amb_].mean().round(2),g[~amb_].std().round(2),
          'frac correct sign',np.mean((g>0)==amb_).round(2),'|r|',np.linalg.norm(r).round(2),'cos(d,mu)',(d@mu).round(2))
# leave-one-tuple-out check of sign generalization
tup_=TF.tup.values
for l in [18,22]:
    X=H[l].astype(np.float64); Z=X/np.sqrt((X**2).mean(1,keepdims=True)); ok=[]
    for t in np.unique(tup_):
        tr=tup_!=t; d=Z[tr&amb_].mean(0)-Z[tr&~amb_].mean(0); d/=np.linalg.norm(d); mu=Z[tr].mean(0); mu/=np.linalg.norm(mu)
        r=d-((Z[tr]@d).mean()/(Z[tr]@mu).mean())*mu; g=Z[~tr]@r; ok+=list((g>0)==amb_[~tr])
    print(l,'LOTO sign acc',np.mean(ok).round(2),len(ok))
```