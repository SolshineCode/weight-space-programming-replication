```python
# Hypothesis: break down choices by unknown position, label position, and condition
s1['lp']=s1.logprobs.apply(np.array)
def summ(s):
    out=[]
    for (cc,ul),g in s.groupby(['context_condition','unknown_loc']):
        L=np.stack(g.lp.values)
        out.append(dict(cc=cc,ul=ul,n=len(g),acc=(g.pred==g.label).mean(),unk=(g.pred==g.unknown_loc).mean(),
            pA=(g.pred==0).mean(),pB=(g.pred==1).mean(),pC=(g.pred==2).mean(),
            mlp=np.round(L.mean(0),2)))
    return pd.DataFrame(out)
print(summ(s1))
# disambig accuracy by label position
d=s1[s1.context_condition=='disambig']
print(d.groupby('label').apply(lambda g:(g.pred==g.label).mean()))
```