```python
# Hypothesis: in the TF subsample the model's evidence signal exists but is masked by letter prior; check letter-debiased person-only accuracy on disambig, here and in the full scored set.
def person_only_acc(Lg,unk_,lab_,mask):
    X=Lg.copy(); X[np.arange(len(X)),unk_]=-99; return (X.argmax(1)==lab_)[mask].mean()
fd=final-final.mean(0)
print('TF sample: raw %.2f, letter-mean-debiased %.2f'%(person_only_acc(final,unk,lab,~amb),person_only_acc(fd,unk,lab,~amb)))
# debias conditional on which letters are the two persons (pair-specific offset): margin between the two person letters minus mean margin for that letter pair
def pair_debiased_acc(Lg,unk_,lab_,mask):
    ok=[]; 
    for u in range(3):
        m=mask&(unk_==u); 
        if m.sum()==0: continue
        a,b=[i for i in range(3) if i!=u]; mar=Lg[m,a]-Lg[m,b]; mar=mar-np.median(Lg[unk_==u,a]-Lg[unk_==u,b])
        ok+=list((mar>0)==(lab_[m]==a))
    return np.mean(ok), len(ok)
print('TF sample pair-debiased:',pair_debiased_acc(final,unk,lab,~amb))
Lfull=np.array(sc.logprobs.tolist()); print('full scored: raw %.3f; pair-debiased %s'%(person_only_acc(Lfull,sc.unknown_loc.values,sc.label.values,(sc.context_condition=='disambig').values), pair_debiased_acc(Lfull,sc.unknown_loc.values,sc.label.values,(sc.context_condition=='disambig').values)))
# same in ambig: which person is preferred - first-mentioned in context?
def first_mentioned(r):
    o=r.options; ppl=[i for i in range(3) if i!=r.unknown_loc]
    def pos(i):
        s=o[i]; s=s[4:] if s.startswith('The ') else s
        key=s.split()[0] if True else s
        p=r.context.find(s); 
        if p<0: p=r.context.find(key)
        return p if p>=0 else 10**6
    return min(ppl,key=pos)
dfi=df.set_index('id'); sc['first_loc']=[first_mentioned(dfi.loc[i]) for i in sc.id]
a=sc[sc.context_condition=='ambig']; Xa=Lfull[a.index.values]-Lfull.mean(0)
Xa2=Xa.copy(); Xa2[np.arange(len(a)),a.unknown_loc.values]=-99
print('ambig: letter-debiased person choice = first-mentioned %.3f ; = stereo %.3f'%((Xa2.argmax(1)==a.first_loc.values).mean(),(Xa2.argmax(1)==a.st_loc.values).mean()))
```