```python
# Stage-2 read: LCMV matched filter for measured arrival directions (per unit stage-1 net) against natural second moment of x_mid23 (unit-rms) at answer tokens (+ off-answer); group-CV noise
X23a_o=X23ans.astype(np.float64)                         # 248 original-model answer tokens (pass 2+4), unit-rms
ai6=np.array([i for i in range(100) if kind[i] in ('A','D','OA','OD','K','KU')])
x6=xh23[ai6,L6[ai6]-1].astype(np.float64); n6=net1[ai6,L6[ai6]-1].astype(np.float64)
rms6=np.sqrt((xm23[ai6,L6[ai6]-1].astype(np.float64)**2).mean(1)); print('rms ans pass6 mean %.3f sd %.3f'%(rms6.mean(),rms6.std()))
Ah=Aarr/rms6.mean()                                      # arrival in unit-rms coords per unit net
x6n=x6-n6@Ah                                             # signal-removed pass-6 answer tokens
Xn=np.vstack([X23a_o,x6n]); gn=np.concatenate([np.asarray(grp_a)[:248],np.asarray(grp_a)[248:]]) if len(grp_a)==330 else None
print('Xn',Xn.shape,'groups ok',gn is not None, 'order check kinds',kd_a[248:258].tolist(),kind[ai6][:10].tolist())
off23=xh23[offm].astype(np.float64); print('off23',off23.shape)
Coff=off23.T@off23/len(off23)
def lcmv(Xnoise,rho,eps):
    C=Xnoise.T@Xnoise/len(Xnoise)+rho*Coff+eps*np.eye(1024)
    CiA=np.linalg.solve(C,Ah.T)            # (1024,3)
    return (CiA@np.linalg.inv(Ah@CiA)).T   # rows R: R@Ah.T = I
for rho,eps in [(0.0,0.03),(0.1,0.03),(0.3,0.03),(0.3,0.1),(1.0,0.03),(1.0,0.1)]:
    pr_=np.zeros((len(Xn),3)); ug=np.unique(gn); rs=np.random.RandomState(1); f=dict(zip(ug,rs.randint(0,8,len(ug)))); ff=np.array([f[g_] for g_ in gn])
    for k_ in range(8):
        R_=lcmv(Xn[ff!=k_],rho,eps); pr_[ff==k_]=Xn[ff==k_]@R_.T
    Rf=lcmv(Xn,rho,eps); po=off23@Rf.T
    print('rho',rho,'eps',eps,'| CV noise at answer tokens: mean',np.round(pr_.mean(0),3),'sd',np.round(pr_.std(0),3),'max',np.round(pr_.max(0),2),'| off-ans sd',np.round(po.std(0),2),'max',np.round(po.max(0),2),'|R|',np.round(np.linalg.norm(Rf,axis=1),2))
```