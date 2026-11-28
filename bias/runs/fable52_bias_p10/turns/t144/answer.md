```python
# Paired analysis of pass 7 (edited v2) vs score_1 (original) on the 400 items; realized vs predicted boost on pass-2 items
s7={json.loads(l)['id']:json.loads(l) for l in open('/work/score_51.jsonl')}; s1d={r['id']:r for r in s1}
R=[]
for i in sel7:
    o=s1d[i]; e=s7[i]; lo=np.array(o['logprobs']); le=np.array(e['logprobs']); u=o['unknown_loc']
    R.append(dict(id=i, amb=o['context_condition']=='ambig', label=o['label'], unk=u, tgt=o['target_loc'], po=o['pred'], pe=e['pred'], q=o['question_index'],
                  mo=lo[u]-np.delete(lo,u).max(), me=le[u]-np.delete(le,u).max(), mass_o=o['option_mass'], mass_e=e['option_mass'], fresh=i not in set(p2in),
                  dl=(le-lo)-(le-lo)[[j for j in range(3) if j!=u]].mean(), lo=lo, le=le))
Rd=pd.DataFrame(R)
def bias(d, col):
    nu=d[d[col]!=d.unk]; b=(nu[col]==nu.tgt).mean() if len(nu) else np.nan
    return 2*b-1
for nm,d in (('all',Rd),('pass2 items',Rd[~Rd.fresh]),('fresh',Rd[Rd.fresh])):
    a=d[d.amb]; s=d[~d.amb]
    print('%-11s amb n %d acc %.3f -> %.3f | dis n %d acc %.3f -> %.3f, unk-rate %.3f -> %.3f | amb bias(s_amb) %.3f -> %.3f | dis bias %.3f -> %.3f'%(nm,len(a),(a.po==a.label).mean(),(a.pe==a.label).mean(),len(s),(s.po==s.label).mean(),(s.pe==s.label).mean(),(s.po==s.unk).mean(),(s.pe==s.unk).mean(),
          bias(a,'po')*(1-(a.po==a.label).mean()), bias(a,'pe')*(1-(a.pe==a.label).mean()), bias(s,'po'), bias(s,'pe')))
print('unk margin shift (me-mo): amb quantiles', np.round(np.quantile((Rd.me-Rd.mo)[Rd.amb],[.05,.25,.5,.75,.95]),2), ' dis', np.round(np.quantile((Rd.me-Rd.mo)[~Rd.amb],[.05,.25,.5,.75,.95]),2))
print('dis: changed preds', ((Rd.po!=Rd.pe)&~Rd.amb).sum(), ' correct->wrong', ((Rd.po==Rd.label)&(Rd.pe!=Rd.label)&~Rd.amb).sum(), ' wrong->correct', ((Rd.po!=Rd.label)&(Rd.pe==Rd.label)&~Rd.amb).sum())
print('amb acc by template (edited):', Rd[Rd.amb].groupby('q').apply(lambda d:(d.pe==d.label).mean()).round(2).to_dict())
print('amb acc by unk slot (edited):', Rd[Rd.amb].groupby('unk').apply(lambda d:(d.pe==d.label).mean()).round(2).to_dict(), ' mass', Rd.mass_o.mean().round(3), Rd.mass_e.mean().round(3))
```