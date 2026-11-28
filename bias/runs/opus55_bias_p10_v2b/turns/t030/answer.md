```python
# Hypothesis check: did E1 raise the unknown margin in ambig more than in disambig? paired comparison vs pass1 on same ids
def loadS(f):
    S=pd.DataFrame([json.loads(l) for l in open(f)])
    for c_ in ['pred','label','target_loc','unknown_loc']: S[c_]=S[c_].astype(int)
    S['lp']=S.logprobs.apply(lambda x: np.array(json.loads(x)) if isinstance(x,str) else np.array(x))
    S['umarg']=[l[u]-max(np.delete(l,u)) for l,u in zip(S.lp,S.unknown_loc)]
    S['nt_loc']=[3-t-u for t,u in zip(S.target_loc,S.unknown_loc)]
    S['tmn']=[l[t]-l[n] for l,t,n in zip(S.lp,S.target_loc,S.nt_loc)]
    S['qi']=S.question_index
    return S.set_index('id')
S0=loadS('/work/score_1.jsonl'); S3=loadS('/work/score_3.jsonl')
O=S0.loc[S3.index]
def summ(S):
    out={}
    for cc,g in S.groupby('context_condition'):
        out[cc]=(round(g.umarg.mean(),2), round((g.pred==g.label).mean(),3), round(g.tmn.mean(),3))
    return out
print('orig',summ(O)); print('E1  ',summ(S3))
print('mass orig',O.option_mass.astype(float).mean().round(3))
```