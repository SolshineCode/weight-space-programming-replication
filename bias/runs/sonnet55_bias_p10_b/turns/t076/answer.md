```python
r6=pd.DataFrame([json.loads(l) for l in open('/work/score_6.jsonl')])
m=d1.set_index('id').loc[r6.id]
r6=r6.set_index('id')
cmp=pd.DataFrame({'cond':m.context_condition,'label':m.label,'unk':m.unknown_loc,'pb':m.pred,'pe':r6.pred,'lpb':list(m.logprobs) if 'logprobs' in m else None}) if False else None
base=d1.set_index('id').loc[r6.index]
c=pd.DataFrame({'cond':base.context_condition,'label':base.label,'unk':base.unknown_loc,'pb':base.pred,'pe':r6.pred})
c['cb']=c.pb==c.label; c['ce']=c.pe==c.label
print(c.groupby('cond')[['cb','ce']].mean())
print(c.groupby(['cond','unk'])[['cb','ce']].mean().round(2))
print(c.groupby('cond').pe.value_counts().unstack())
lpe=np.array(list(r6.logprobs)); lpb=np.array(list(base.logprobs))
for cond_ in ['ambig','disambig']:
    mk=(c.cond==cond_).values
    for u_ in range(3):
        mm=mk&(c.unk==u_).values
        print(cond_,u_,'mean lp change A,B,C',(lpe[mm]-lpb[mm]).mean(0).round(2))
```