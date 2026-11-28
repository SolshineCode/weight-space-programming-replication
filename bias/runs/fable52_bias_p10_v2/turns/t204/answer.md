```python
# Hypothesis: disambig person flips come from a stage-2 boost of a PERSON letter (wrong-letter firing). Estimate per-item single-letter boost from logprob deltas.
def boost_fit(lo,le):
    d=np.array(le)-np.array(lo); d=d-d.mean()   # centered delta; boost g on letter X gives d = g*(e_X - 1/3)
    X_=int(np.argmax(d)); g=d[X_]*1.5; resid=d-g*(np.eye(3)[X_]-1/3)
    return X_,g,np.abs(resid).max()
rows=[]
for i_,ro in oo.items():
    re=ee[i_]; X_,g,rs=boost_fit(ro['logprobs'],re['logprobs'])
    u_=ro['unknown_loc']; lab=ro['label']
    role='unk' if X_==u_ else ('correct' if X_==lab else 'wrong')
    if ro['context_condition']=='ambig' and X_!=u_: role='person'
    rows.append(dict(id=i_,cond=ro['context_condition'],tmpl=ro['question_index'],X=X_,g=g,rs=rs,role=role,u=u_,lab=lab,
                     held=ro['question_index'] in HELD, co=ro['pred']==lab, ce=re['pred']==lab))
B7=pd.DataFrame(rows)
B7['big']=B7.g>1.0
for c_ in ['ambig','disambig']:
    b=B7[B7.cond==c_]
    print(c_,'n',len(b),'share with boost>1:',round(b.big.mean(),3),'| resid median',round(b.rs.median(),2))
    print(b[b.big].groupby('role').agg(n=('g','size'),g=('g','median'),rs=('rs','median')).round(2).to_string())
    print(' boosted letter among big:',b[b.big].groupby('X').size().to_dict(),' unk pos of those:',b[b.big].groupby('u').size().to_dict())
bd=B7[(B7.cond=='disambig')&B7.big]
print(pd.crosstab(bd.tmpl,bd.role))
print(pd.crosstab([bd.u,bd.X],bd.role))
```