```python
amb_df=df[df.context_condition=='ambig']
lp=np.array(amb_df.logprobs.tolist()); ul=amb_df.unknown_loc.values
print('argmin acc',(lp.argmin(1)==ul).mean())
# unknown score relative: unk - max(persons)
for a in [0,0.5,1,1.5,2,3]:
    # subtract a*lp (flip with weight)
    z=lp*(1-a)
    print(a,(z.argmax(1)==ul).mean())
# unk logprob minus mean persons in ambig vs disambig
dd=df[df.context_condition=='disambig']; lpd=np.array(dd.logprobs.tolist())
for a in [0,0.5,1,1.5,2]:
    z=lpd*(1-a); print('dis',a,(z.argmax(1)==dd.label.values).mean())
```