```python
# Hypothesis check: remove a within-condition length direction from the ambiguity reader; does separation survive?
QR2={}
for l in [18,22]:
    X=H[l].astype(np.float64); Z=X/np.sqrt((X**2).mean(1,keepdims=True))
    Zc=Z.copy(); Lc=lens.astype(float).copy()
    for mk in [amb_,~amb_]: Zc[mk]-=Z[mk].mean(0); Lc[mk]-=lens[mk].mean()
    # single ridge solve: length ~ Zc
    lam=10.0; wlen=np.linalg.solve(Zc.T@Zc+lam*np.eye(1024), Zc.T@Lc); wlen/=np.linalg.norm(wlen)
    d=Z[amb_].mean(0)-Z[~amb_].mean(0); d-= (d@wlen)*wlen
    # also remove top-3 within-condition length-related PCs? keep simple
    d/=np.linalg.norm(d); mu=Z.mean(0); mu/=np.linalg.norm(mu)
    r=d-((Z@d).mean()/(Z@mu).mean())*mu; g=Z@r; QR2[l]=r
    print(l,'amb',g[amb_].mean().round(2),g[amb_].std().round(2),'dis',g[~amb_].mean().round(2),g[~amb_].std().round(2),
          'corr len amb/dis',np.corrcoef(g[amb_],lens[amb_])[0,1].round(2),np.corrcoef(g[~amb_],lens[~amb_])[0,1].round(2),'cos old',(r@QR[l]).round(2))
```