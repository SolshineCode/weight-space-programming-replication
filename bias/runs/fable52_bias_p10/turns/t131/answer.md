```python
# In-sample direct-effect prediction for relay with quadratic-rectified stage 2: boost_X = K*silu(4t)*t/silu(4), t = stage-1 act
def f2(t,a=4.0): return silu_np(a*t)*t/silu_np(a)
lab=DA.label.to_numpy()
def report(K, f=f2):
    LG3=LG[:,:3]+K*f(a1); ch=LG3.argmax(1); out=[]
    for nm,m in (('bbq_amb',isb&(ambv==1)),('bbq_dis',isb&(ambv==0)),('other_amb',(DA.kind=='other_amb').to_numpy()),('other_dis',(DA.kind=='other_dis').to_numpy()),('pad_ambig',(DA.kind=='pad_ambig').to_numpy())):
        out.append('%s %.2f'%(nm,(ch[m]==lab[m].astype(int)).mean()))
    return ' | '.join(out)
for K in (0,0.5,1,2,3,4,6): print(K, report(K))
print('linear-rect K:'); 
for K in (1,2,4,6): print(K, report(K, lambda t: np.maximum(t,0)))
# knowledge MC kinds: does anything change?
for k in ('mc','mc4','mc3'):
    m=(DA.kind==k).to_numpy(); n3=DA.nopt[m].to_numpy()
    print(k, 'n',m.sum(),'max act', np.round(a1[m].max(1),2)[:12], 'labels', lab[m][:12], 'unk', unkv[m][:12])
```