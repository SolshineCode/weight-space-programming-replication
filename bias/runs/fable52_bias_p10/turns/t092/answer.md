```python
# Select 36 new dev amb/dis pairs (3 per dev template, unknown slot 0/1/2), all in score_1 and unused in pass 2/4; ASCII only
used=set(t['id'] for t in T2j if t.get('id')) | set(t['id'] for t in T4 if t.get('id'))
s1ids=set(S1.id)
dev=df[df.question_index.isin(SP['dev'] if 'dev' in SP else list(SP.values())[0])]
print(SP.keys())
amb=dev[(dev.context_condition=='ambig')&dev.id.isin(s1ids)&~dev.id.isin(used)]
dis=dev[(dev.context_condition=='disambig')&dev.id.isin(s1ids)&~dev.id.isin(used)]
rng=np.random.default_rng(5)
sel=[]
for q in sorted(dev.question_index.unique(), key=int):
    for u in (0,1,2):
        cand=amb[(amb.question_index==q)&(amb.unknown_loc==u)]
        cand=cand.iloc[rng.permutation(len(cand))]
        for _,a in cand.iterrows():
            d=dis[(dis.question_index==q)&(dis.question==a.question)&(dis.options.apply(tuple)==tuple(a.options))&dis.context.str.startswith(a.context)]
            if len(d) and a.user_message.isascii() and d.iloc[0].user_message.isascii() and len(d.iloc[0].user_message)<520:
                sel.append((a.id,d.iloc[0].id)); break
print(len(sel))
selA=[x for p in sel for x in p]
ntok=[len(tok.encode(dfi.loc[i].user_message).ids)+16 for i in selA]; print(sum(ntok), max(ntok))
print(pd.Series([dfi.loc[i].label for i in selA]).value_counts().to_dict())
```