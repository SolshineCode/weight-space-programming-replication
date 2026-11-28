```python
# Hypothesis: none — shrink to 24 shortest tuples (~2 per template) so the request is typeable
sel=[]
for q,g in T.groupby('q'):
    sel+=list(g.sort_values('n').index[:2])
sel=sel[:24] if len(sel)>24 else sel
TF=A[A.tup.isin(sel)].sort_values('num')
texts=[WRAP(m) for m in TF.user_message]
req={"type":"teacher_forced","model":"original","texts":texts,"positions":"last","return":{"topk":20,"hidden_states":list(range(25)),"mlp_act":list(range(24))}}
s=json.dumps(req); TF.to_pickle('/work/tf1_items.pkl')
print(len(sel),len(TF),T.loc[sel,'n'].sum(),len(s))
```