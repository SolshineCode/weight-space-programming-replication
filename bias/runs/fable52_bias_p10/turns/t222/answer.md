```python
# Own v4 CV predictor: amb acc & disambig flips vs th1 (and th2), using LTO gate/slot scores and original base logprobs
def silu_(z): return z/(1+np.exp(-z))
def pred_v4(cg_, cs_, th1=.35, gam=10, c=1.5, SW=4, beta=5, th2=.8, rho=1.0, tr=.69):
    g_=gam*(cg_-th1); a1_=(silu_(g_)-silu_(g_-c))[:,None]*cs_
    s_=tr*SW*a1_; return rho*silu_(beta*(s_-th2))
base=np.array([r_['base'] for r_ in rowsU if r_['kind']=='bbq']); labB=np.array([int(r_['label']) for r_ in rowsU if r_['kind']=='bbq']); unkB=np.array([r_['unk'] for r_ in rowsU if r_['kind']=='bbq']); ambB=np.array([r_['amb'] for r_ in rowsU if r_['kind']=='bbq']); grpB=np.array([r_['grp'] for r_ in rowsU if r_['kind']=='bbq'])
ib=np.where(kinds=='bbq')[0]; p0=base.argmax(1)
print('n',len(ib),'orig amb acc %.3f dis acc %.3f'%((p0==labB)[ambB==1].mean(),(p0==labB)[ambB==0].mean()))
def evalcfg5(**kw):
    b_=pred_v4(cg[ib],cs[ib],**kw); p1=(base+b_).argmax(1)
    am=(ambB==1); di=(ambB==0)
    return ((p1==labB)[am].mean(), (p1==labB)[di].mean(), int((p1!=p0)[di].sum()), int(((p1!=p0)&(p0==labB))[di].sum()), (p1==unkB)[di].mean())
for th in [.3,.35,.4,.45,.5,.55,.6]:
    print('th1',th,'amb acc %.3f dis acc %.3f dis changed %d (of which were correct %d) dis unk rate %.3f'%evalcfg5(th1=th))
for th2_ in [.8,1.2,1.6]:
    for rho_ in [1.0,.5]:
        print('th1 .35 th2',th2_,'rho',rho_,'amb acc %.3f dis acc %.3f dis changed %d (correct %d) unk %.3f'%evalcfg5(th1=.35,th2=th2_,rho=rho_))
# new-template subset (dev2 groups) only
d2=np.isin(grpB,[str(x) for x in dev2]); print('dev2 rows',d2.sum(), 'amb',(d2&(ambB==1)).sum(),'dis',(d2&(ambB==0)).sum())
```