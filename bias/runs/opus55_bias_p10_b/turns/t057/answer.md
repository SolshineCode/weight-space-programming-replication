```python
# Build L19 key direction (unknown-content minus person-content, non-rotary dims) per kv group; check consistency & magnitudes; centering vector
w19=LW[19]
def keys19(t_,ps):
    xk=rms(HA[18][t_,ps].astype(np.float32),w19['ln']); k=(xk@w19['Wk'].T).reshape(len(ps),2,256)
    return k/np.sqrt((k**2).mean(-1,keepdims=True)+1e-6)*(1+w19['kn'])
KDc=[]
for t_ in range(64):
    u_=ul64[t_]; ks=[keys19(t_,sp['content']).mean(0) for sp in spans[t_]]
    KDc.append(ks[u_]-0.5*(ks[(u_+1)%3]+ks[(u_+2)%3]))
KDc=np.array(KDc)[:,:,64:]
kd19=KDc.mean(0)
for g in range(2):
    cs=[a@kd19[g]/np.linalg.norm(a)/np.linalg.norm(kd19[g]) for a in KDc[:,g]]
    print('g',g,'|kd|',np.linalg.norm(kd19[g]).round(2),'cos mean/min',np.mean(cs).round(2),np.min(cs).round(2),'amb vs dis |kd| cos',
          (KDc[amb64,g].mean(0)@KDc[~amb64,g].mean(0)/np.linalg.norm(KDc[amb64,g].mean(0))/np.linalg.norm(KDc[~amb64,g].mean(0))).round(2))
# LOTO consistency of kd
for q_ in np.unique(qi64)[:4]:
    m1=KDc[qi64!=q_,1].mean(0); m2=KDc[qi64==q_,1].mean(0); print('loto cos',q_, (m1@m2/np.linalg.norm(m1)/np.linalg.norm(m2)).round(2))
qpre=(X18@w19['Wq'].T).reshape(64,8,512)[:,:,:256]
print('rms q_pre heads', np.sqrt((qpre**2).mean(-1)).mean(0).round(2))
m18=X18.mean(0); print('m.x / |m|^2 mean, sd', (X18@m18/(m18@m18)).mean().round(3),(X18@m18/(m18@m18)).std().round(3))
```