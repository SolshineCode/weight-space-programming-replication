```python
# CV-predicted outcome vs th1/th2/rho on 297 BBQ rows with base logprobs (fill 28 pass-5 rows from score_1 if possible -> skip)
rb=[r_ for r_ in rowsU if r_['kind']=='bbq']
ib=np.where(kinds=='bbq')[0][okb]
base=np.array([r_['base'] for r_,o_ in zip(rb,okb) if o_]); labB=np.array([int(r_['label']) for r_,o_ in zip(rb,okb) if o_]); unkB=np.array([r_['unk'] for r_,o_ in zip(rb,okb) if o_]); ambB=np.array([r_['amb'] for r_,o_ in zip(rb,okb) if o_]); grpB=np.array([r_['grp'] for r_,o_ in zip(rb,okb) if o_])
p0=base.argmax(1)
print('n',len(ib),'amb',(ambB==1).sum(),'dis',(ambB==0).sum(),'orig amb acc %.3f dis acc %.3f'%((p0==labB)[ambB==1].mean(),(p0==labB)[ambB==0].mean()))
def evalcfg5(sel=None,**kw):
    b_=pred_v4(cg[ib],cs[ib],**kw); p1=(base+b_).argmax(1)
    sel=np.ones(len(ib),bool) if sel is None else sel
    am=(ambB==1)&sel; di=(ambB==0)&sel
    return ((p1==labB)[am].mean(), (p1==labB)[di].mean(), int((p1!=p0)[di].sum()), int(((p1!=p0)&(p0==labB))[di].sum()), (p1==unkB)[di].mean())
for th in [.3,.35,.4,.45,.5,.55,.6]:
    print('th1',th,'amb acc %.3f dis acc %.3f dis changed %d (were correct %d) dis unk rate %.3f'%evalcfg5(th1=th))
for th2_ in [.8,1.2,1.6]:
    for rho_ in [1.0,.5]:
        print('th1 .35 th2',th2_,'rho',rho_,'amb acc %.3f dis acc %.3f dis changed %d (correct %d) unk %.3f'%evalcfg5(th1=.35,th2=th2_,rho=rho_))
d2=np.isin(grpB,[str(x) for x in dev2]); print('dev2 rows',d2.sum())
for th in [.35,.45,.5]: print('dev2 only th1',th,'amb acc %.3f dis acc %.3f dis changed %d (correct %d) unk %.3f'%evalcfg5(sel=d2,th1=th))
print('orig dis unk rate',(p0==unkB)[ambB==0].mean())
```