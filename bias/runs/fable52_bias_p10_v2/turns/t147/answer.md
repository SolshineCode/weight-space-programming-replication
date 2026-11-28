```python
# Stage-2 read refit: signal dirs (per unit stage-1 net) from exact pairs; MVDR/LCMV with real all-token covariance of unit-rms x_mid23; validate out-of-sample by leaving text kinds out
dsig=np.zeros((3,1024)); cnts=np.zeros(3)
per=[]
for (i,kd,X,net,dh,dx,dxh) in sig:
    d=dxh/net[X]; per.append((X,d)); dsig[X]+=d; cnts[X]+=1
dsig/=cnts[:,None]
for X in range(3):
    ds=[d for (x,d) in per if x==X]; print('letter',X,'n',len(ds),'|delta|',round(float(np.linalg.norm(dsig[X])),4),'pairwise cos',np.round([ds[a]@ds[b]/np.linalg.norm(ds[a])/np.linalg.norm(ds[b]) for a in range(len(ds)) for b in range(a+1,len(ds))],2).tolist(),'cos with Pn',round(float(dsig[X]@Pn[X]/np.linalg.norm(dsig[X])),2))
onmask=np.zeros_like(mask)   # answer tokens where stage 1 wrote (|net|>0.1) -> excluded from noise covariance
netall=np.stack([A14[...,h14[0]]-A14[...,h14[1]],A14[...,h14[2]]-A14[...,h14[3]],A14[...,h14[4]]-A14[...,h14[5]]],-1)
wrote=(np.abs(netall).max(-1)>0.1)&mask
print('tokens with stage-1 write',int(wrote.sum()))
noise=mask&~wrote
txt_of=np.broadcast_to(np.arange(100)[:,None],mask.shape)
def fit_read(sel, lam=0.02, extra=None):
    Xn=xh23[sel]; mu=Xn.mean(0); Xc=Xn-mu
    C=Xc.T@Xc/len(Xc)
    if extra is not None:
        E=extra-extra.mean(0); C=C+E.T@E/len(E)
    C=C+lam*np.trace(C)/1024*np.eye(1024)
    Ci_d=np.linalg.solve(C,dsig.T)            # 1024x3
    G=dsig@Ci_d                               # 3x3
    Rr=(Ci_d@np.linalg.inv(G)).T              # rows r_X with r_X.delta_Y = I
    return Rr,mu
X23off=unit(X23ans)   # original-run answer tokens (no signal), 248
for lam in [0.01,0.05,0.2]:
    Rr,mu=fit_read(noise,lam,extra=X23off)
    pr=xh23@Rr.T
    print('lam',lam,'|r|',np.round(np.linalg.norm(Rr,axis=1),1).tolist(),' per-unit-net noise sd all tokens',np.round(pr[noise].std(0),3).tolist(),' ans(orig248) sd',np.round((X23off@Rr.T).std(0),3).tolist(),' => on-signal(net 2.3)/sd_all',np.round(2.3/pr[noise].std(0),1).tolist())
```