```python
# Pass-8 chain diagnostics: stage-1 act (MLP18 NB) -> s at mid23 -> stage-2 act (MLP23 NB23) -> logit shift, vs margin needed.
a1=a18[:,NB]; a2=a23[:,NB23]
idx=np.arange(149)
a1u=a1[idx,unk8]; a2u=a2[idx,unk8]
shift=(lg_ed-lg_no)  # logit shift per option
shu=shift[idx,unk8]
need=np.array([np.max(np.delete(lg_no[i],unk8[i]))-lg_no[i,unk8[i]] for i in range(149)])
def q(x): return np.round(np.quantile(x,[.1,.25,.5,.75,.9]),2)
for nm,m in [('amb',amb8),('dis',~amb8)]:
    print(nm,'stage1 act@unk',q(a1u[m]),'| stage1 max other',q(np.array([np.max(np.delete(a1[i],unk8[i])) for i in idx[m]])))
    print('   stage2 act@unk',q(a2u[m]),'| shift@unk',q(shu[m]),'| need',q(need[m]))
m=amb8
print('corr a1u vs a2u',np.corrcoef(a1u[m],a2u[m])[0,1].round(3))
# s at mid23 implied: stage2 act = silu(2.5 s-2.5)*s
print('ratio shu/a2u',q(shu[m][a2u[m]>0.05]/a2u[m][a2u[m]>0.05]))
print('amb success', (ch8[m]==unk8[m]).mean(), ' fails: need>shift', np.mean(need[m]>shu[m]))
# among failures: was stage-1 slot wrong or gate weak?
fail=m&(ch8!=unk8)
print('fails n',fail.sum(),' stage1 argmax==unk',np.mean(a1[fail].argmax(1)==unk8[fail]),' a1u',q(a1u[fail]),' need',q(need[fail]))
print('success a1u',q(a1u[m&(ch8==unk8)]))
```