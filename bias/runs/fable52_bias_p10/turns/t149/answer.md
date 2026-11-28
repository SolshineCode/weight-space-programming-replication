```python
# plan pass 8 selection (SP['dev'], SP['ho'] contents?)
print(SP['dev'][:5], len(SP['dev']), SP['ho'][:5], len(SP['ho']))
ho=['29','34','36','39','41','44','48','49','12','18','24','25','9']
if len(SP['ho'])>20: print('ho ids templates:', sorted(set(dfi.loc[SP['ho']].question_index)))
print(df[df.question_index.isin(ho)].groupby('question_index').size().to_dict())
rng3=np.random.default_rng(11); perm=list(rng3.permutation(ho)); final_ho=sorted(perm[:5]); dev2=sorted(perm[5:]); print('final held-out', final_ho, 'dev2', dev2)
def pick_items(templates, n_amb, n_dis, pool, seed):
    r=np.random.default_rng(seed); out=[]
    for q in templates:
        for cond,n in (('ambig',n_amb),('disambig',n_dis)):
            g=pool[(pool.question_index==q)&(pool.context_condition==cond)]
            ids=[]
            for u in range(3):
                gi=g[g.unknown_loc==u]['id'].to_numpy().copy(); r.shuffle(gi); ids.append(list(gi))
            k=0
            while k<n and sum(len(x) for x in ids)>0:
                for u in range(3):
                    if ids[u] and k<n: out.append(ids[u].pop()); k+=1
    return out
sel_a=pick_items(dev2, 8, 5, df[df.question_index.isin(dev2)], 1)
weak=['17','28','47','21','32']
sel_b=pick_items(weak, 6, 3, df[df.question_index.isin(weak)&~df.id.isin(used)], 2)
sel8=sel_a+sel_b
tx8=[wrap(dfi.loc[i].user_message) for i in sel8]; L8=[len(tok.encode(t).ids) for t in tx8]
print(len(sel_a), len(sel_b), 'tokens', sum(L8), 'max', max(L8), dfi.loc[sel8].context_condition.value_counts().to_dict(), dfi.loc[sel8].unknown_loc.value_counts().to_dict())
```