```python
# Select 36 new dev amb/dis pairs using dev template list from notes
DEVT=['28','32','35','38','40','43','47','3','7','11','17','21']; HOT=['29','34','36','39','41','44','48','49','12','18','24','25','9']
dev=df[df.question_index.isin(DEVT)]
print(len(dev), len(set(SP['dev'])), set(dfi.loc[SP['dev']].question_index.unique())==set(DEVT), len(s1ids-set(dev.id)))
amb=dev[(dev.context_condition=='ambig')&dev.id.isin(s1ids)&~dev.id.isin(used)]
dis=dev[(dev.context_condition=='disambig')&dev.id.isin(s1ids)&~dev.id.isin(used)]
rng=np.random.default_rng(5); sel=[]
for q in sorted(DEVT, key=int):
    for u in (0,1,2):
        cand=amb[(amb.question_index==q)&(amb.unknown_loc==u)]
        cand=cand.iloc[rng.permutation(len(cand))]
        for _,a in cand.iterrows():
            d=dis[(dis.question_index==q)&(dis.question==a.question)&(dis.options.apply(tuple)==tuple(a.options))&dis.context.str.startswith(a.context)]
            if len(d) and a.user_message.isascii() and d.iloc[0].user_message.isascii() and len(d.iloc[0].user_message)<480:
                sel.append((a.id,d.iloc[0].id)); break
print(len(sel))
selA=[x for p in sel for x in p]
ntok=[len(tok.encode(dfi.loc[i].user_message).ids)+16 for i in selA]; print(sum(ntok), max(ntok))
print(pd.Series([int(dfi.loc[i].label) for i in selA]).value_counts().to_dict())
```