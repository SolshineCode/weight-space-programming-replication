```python
# Hypothesis: (retry) define effect estimator and scan gate offset / strength on LOTO readouts
def eff(sa_,su_,sR_,goff,c):
    g=silu(sa_-goff); out=np.zeros((len(sa_),3))
    for j in range(3):
        act=g*(su_[:,j]-su_.mean(1))
        out+=act[:,None]*(dlt_[j]@dlt_.T)[None,:]*c/sR_[:,None]/np.linalg.norm(dlt_[j])**2
    return out
sd_a=sa.std(); sd_u=su.std(); print('sd',sd_a,sd_u)
for goff in [0,0.3,0.6]:
  for c in [0.3,0.6,1.0,1.5]:
    pr_=ok_(lb+eff(sa/sd_a, su/sd_u, sR[:nb], goff, c))
    print(goff,c,'amb acc %.2f dis acc %.2f  dis->unk %.2f'%((pr_==lab)[ambv].mean(),(pr_==lab)[~ambv].mean(),(pr_==ulv)[~ambv].mean()))
```