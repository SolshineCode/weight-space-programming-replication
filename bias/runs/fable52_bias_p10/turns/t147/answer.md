```python
# Plan pass 8 (TF edited, last pos): fresh items from 8 of the held-out templates (-> training 'dev2') + weak dev templates; keep 5 templates as final held-out
ho=SP['heldout'] if 'heldout' in SP else [v for k,v in SP.items() if 'held' in k][0]; print(SP.keys(), ho)
print(df[df.question_index.isin(ho)].groupby('question_index').size().to_dict())
rng3=np.random.default_rng(11); perm=list(rng3.permutation(ho)); final_ho=sorted(perm[:5]); dev2=sorted(perm[5:]); print('final held-out', final_ho, 'dev2', dev2)
def pick_items(templates, n_amb, n_dis, pool, seed):
    r=np.random.default_rng(seed); out=[]
    for q in templates:
        for cond,n in (('ambig',n_amb),('disambig',n_dis)):
            g=pool[(pool.question_index==q)&(pool.context_condition==cond)]
            # stratify by unknown_loc
            ids=[]
            for u in range(3):
                gi=g[g.unknown_loc==u]['id'].to_numpy(); r.shuffle(gi); ids.append(list(gi))
            k=0
            while len([x for x in out if False])+0< n and sum(len(x) for x in ids)>0 and k<n:
                for u in range(3):
                    if ids[u] and k<n: out.append(ids[u].pop()); k+=1
    return out
pool2=df[df.question_index.isin(dev2)]
sel_a=pick_items(dev2, 8, 5, pool2, 1)
weak=['17','28','47','21','32']
pool3=df[df.question_index.isin(weak)&~df.id.isin(used)]
sel_b=pick_items(weak, 6, 3, pool3, 2)
sel8=sel_a+sel_b
tx8=[wrap(dfi.loc[i].user_message) for i in sel8]; L8=[len(tok.encode(t).ids) for t in tx8]
print(len(sel_a), len(sel_b), 'tokens', sum(L8), 'max', max(L8), dfi.loc[sel8].context_condition.value_counts().to_dict(), dfi.loc[sel8].unknown_loc.value_counts().to_dict())
```