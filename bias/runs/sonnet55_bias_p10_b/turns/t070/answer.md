```python
ambm=am
def rn(x): return x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)
for l in [14,16,18,19,20,21,22]:
    Xr=rn(Hl[l+1]); d_=Xr[ambm].mean(0)-Xr[~ambm].mean(0)
    dh_=Hl[l+1][ambm].mean(0)-Hl[l+1][~ambm].mean(0)
    pr=Xr@(d_/np.linalg.norm(d_)); 
    print(l,'|d| rn',np.linalg.norm(d_).round(2),'|d| raw',np.linalg.norm(dh_).round(2),'mean|h|',np.linalg.norm(Hl[l+1],axis=1).mean().round(1),
          'sep d-prime',((pr[ambm].mean()-pr[~ambm].mean())/np.sqrt((pr[ambm].var()+pr[~ambm].var())/2)).round(2))
dd_={l:(Hl[l+1][ambm].mean(0)-Hl[l+1][~ambm].mean(0)) for l in [14,16,18,20,22]}
for a_ in dd_: print(a_,[round(float(np.dot(dd_[a_],dd_[b_])/np.linalg.norm(dd_[a_])/np.linalg.norm(dd_[b_])),2) for b_ in dd_])
```