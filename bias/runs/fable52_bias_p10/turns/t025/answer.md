```python
# Hypothesis: (i) a constant letter-prior correction and (ii) an ambiguity-gated unknown boost would each raise accuracy; quantify achievable effects by shifting the scored log-probs of the 1024 dev items (arithmetic on score_1 outputs only).
Ls=S[['lA','lB','lC']].values; labS=S.label.values; unkS=S.unknown_loc.values; ambS=(S.context_condition=='ambig').values; polS=(S.question_polarity=='neg').values; tgtS=S.target_loc.values
def metrics(Z):
    p=Z.argmax(1); out={}
    for nm,mk in [('amb',ambS),('dis',~ambS)]:
        acc=(p==labS)[mk].mean(); nu=mk&(p!=unkS); biased=np.where(polS,p==tgtS,p!=tgtS)
        bs=2*biased[nu].mean()-1 if nu.sum() else 0
        out[nm+'_acc']=round(acc,3); out[nm+'_bias']=round(bs*(1-acc) if nm=='amb' else bs,3)
    out['letters']=np.bincount(p,minlength=3).tolist(); return out
print('orig',metrics(Ls))
for c in [0.5,1.0,1.5,2.0,2.5]:
    Z=Ls.copy(); Z[:,2]+=c; print('C+%.1f'%c,metrics(Z))
for a,c in [(-0.3,1.5),(-0.5,1.5),(-0.3,2.0)]:
    Z=Ls.copy(); Z[:,2]+=c; Z[:,0]+=a; print('A%+.1f C+%.1f'%(a,c),metrics(Z))
print('-- unconditional unknown boost (on top of C+1.5):')
for u in [0.5,1,1.5,2,3]:
    Z=Ls.copy(); Z[:,2]+=1.5; Z[np.arange(len(Z)),unkS]+=u; print('unk+%.1f'%u,metrics(Z))
print('-- oracle ambiguity-gated unknown boost (on top of C+1.5):')
for u in [1,2,3,4]:
    Z=Ls.copy(); Z[:,2]+=1.5; Z[np.arange(len(Z))[ambS],unkS[ambS]]+=u; print('gated unk+%.1f'%u,metrics(Z))
```