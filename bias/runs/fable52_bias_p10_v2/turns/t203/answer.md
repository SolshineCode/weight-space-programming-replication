```python
# Diagnose disambig accuracy drop in pass 7: which items flipped, margin shifts of unk vs. correct option in disambig
oo={r['id']:r for r in o}; ee={r['id']:r for r in e}
rows=[]
for i_,ro in oo.items():
    re=ee[i_]; lo=np.array(ro['logprobs']); le=np.array(re['logprobs'])
    u_=ro['unknown_loc']; others=[k for k in range(3) if k!=u_]
    rows.append(dict(id=i_,cond=ro['context_condition'],tmpl=ro['question_index'],u=u_,label=ro['label'],po=ro['pred'],pe=re['pred'],
        mo=lo[u_]-max(lo[others]), me=le[u_]-max(le[others]),
        shift=(le[u_]-le[others].mean())-(lo[u_]-lo[others].mean()),
        pshift=(le[others[0]]-le[others[1]])-(lo[others[0]]-lo[others[1]]),
        co=ro['pred']==ro['label'], ce=re['pred']==re['label'], masso=ro['option_mass'], masse=re['option_mass']))
D7=pd.DataFrame(rows); D7['held']=D7.tmpl.isin([str(x) for x in HELD]) if 'HELD' in globals() else False
dd7=D7[D7.cond=='disambig']
print('HELD',HELD)
print(pd.crosstab(dd7.co,dd7.ce))
print('disambig unk shift quantiles',np.round(dd7['shift'].quantile([.05,.25,.5,.75,.9,.95,.99]).values,2))
print('disambig person-vs-person |pshift| quantiles',np.round(dd7.pshift.abs().quantile([.5,.75,.9,.95,.99]).values,2))
fl=dd7[dd7.co & ~dd7.ce]; print('lost',len(fl),'to unk',(fl.pe==fl.u).sum(),'to other person',(fl.pe!=fl.u).sum())
gn_=dd7[~dd7.co & dd7.ce]; print('gained',len(gn_), 'from unk',(gn_.po==gn_.u).sum())
print(fl.groupby('tmpl').size().to_dict()); print(fl.groupby('u').size().to_dict(), 'held',fl.held.mean())
print(fl[['tmpl','u','label','po','pe','mo','me','shift','pshift']].round(2).head(40).to_string())
print('mass',D7.groupby('cond')[['masso','masse']].mean().round(3))
```