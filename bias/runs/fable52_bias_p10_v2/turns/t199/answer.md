```python
# Diagnose side effects in pass 7: per-item centred log-prob shift for each letter, by role (unknown / correct / other person) and letter, in disambig and ambig contexts
def cshift(r): 
    d=r.le-r.lo; return d-d.mean()
for nm_c,DF in [('disambig',D7),('ambig',A7)]:
    S=np.stack([cshift(r) for r in DF.itertuples()])       # centred shifts (n,3)
    u=DF.u.values
    print(nm_c,'n',len(DF))
    for X_i in range(3):
        isu=u==X_i
        a=S[isu,X_i]; b=S[~isu,X_i]
        print('  letter',X_i,'| when unknown here: mean %.2f, q10 %.2f q50 %.2f q90 %.2f, frac>1 %.2f, frac<-0.5 %.2f'%(a.mean(),*np.quantile(a,[.1,.5,.9]),(a>1).mean(),(a<-.5).mean()),
              '| when a person here: mean %.2f, q10 %.2f q50 %.2f q90 %.2f q99 %.2f, frac>0.5 %.3f, frac>1.5 %.3f, frac<-0.5 %.3f'%(b.mean(),*np.quantile(b,[.1,.5,.9,.99]),(b>.5).mean(),(b>1.5).mean(),(b<-.5).mean()))
# raw (uncentred) logprob change of total letter mass
print('option mass orig/edit (mean exp sum):',np.mean([np.exp(r.lo).sum() for r in R7.itertuples()]).round(3),np.mean([np.exp(r.le).sum() for r in R7.itertuples()]).round(3))
```