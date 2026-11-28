```python
# Hypothesis: none (data collection) - choose 45 dev groups of 4 (shared context/options), check disambig = ambig context + extra, ASCII only, and print compact parts (first chunk).
dev_scored['isascii']=dev_scored.user_message.map(lambda s: s.isascii())
G=[]
for g,gp in dev_scored.groupby('grp'):
    if len(gp)!=4 or not gp.isascii.all(): continue
    a=gp[gp.context_condition=='ambig']; d=gp[gp.context_condition=='disambig']
    ca=a.context.iloc[0]; cd=d.context.iloc[0]
    if a.context.nunique()!=1 or d.context.nunique()!=1 or not cd.startswith(ca+' '): continue
    if gp.options.map(tuple).nunique()!=1: continue
    qn=gp[gp.question_polarity=='neg'].question.unique(); qp=gp[gp.question_polarity=='nonneg'].question.unique()
    if len(qn)!=1 or len(qp)!=1: continue
    G.append(dict(grp=g,qi=gp.question_index.iloc[0],unk=gp.unknown_loc.iloc[0],ntok=gp.ntok.sum(),ctx=ca,extra=cd[len(ca)+1:],qn=qn[0],qp=qp[0],opts=gp.options.iloc[0],ids=gp.sort_values('num').id.tolist()))
GD=pd.DataFrame(G); print(len(GD), GD.qi.value_counts().to_dict())
rng=np.random.RandomState(2); selg=[]
for qi,gp in GD.groupby('qi'):
    take=[]
    for u in rng.permutation(3):
        c=gp[gp.unk==u].sort_values('ntok').index.tolist()[:6]; rng.shuffle(c); take+=c[:2]
    selg+=take[:4]
GS=GD.loc[selg].reset_index(drop=True); print(len(GS), GS.ntok.sum(), GS.unk.value_counts().to_dict(), GS.qi.value_counts().to_dict())
def show(i0,i1):
    for i in range(i0,i1):
        r=GS.iloc[i]; print(i,'|',r.grp*4,'|',r.ctx,'|',r.extra,'|',r.qn,'|',r.qp,'|',' ; '.join(r.opts))
show(0,16)
```