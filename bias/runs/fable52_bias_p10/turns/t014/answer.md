```python
# data collection: finalize pass-2 intended texts (37 groups x4 + 8 padded-ambig + 12 MC), check token total; saved for later verification against meta.json.
keep=[0,1,3,5,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,35,37,38,39,40,41,43]
T2=[]
def um_of(ctx,q,opts): return ctx+" "+q+"\nA. %s\nB. %s\nC. %s\nAnswer with the letter of the correct option only."%tuple(opts)
for gi in keep:
    r=GS.iloc[gi]
    for j,(cond,pol) in enumerate([('ambig','neg'),('disambig','neg'),('ambig','nonneg'),('disambig','nonneg')]):
        ctx=r.ctx if cond=='ambig' else r.ctx+' '+r.extra
        um=um_of(ctx, r.qn if pol=='neg' else r.qp, r.opts)
        row=df[df.id==r.ids[j]].iloc[0]; assert row.user_message==um and row.context_condition==cond and row.question_polarity==pol
        T2.append({'kind':'bbq','id':r.ids[j],'gi':gi,'text':wrap(um)})
for gi in [9,13,17,21,25,29,37,5]:
    r=GS.iloc[gi]; T2.append({'kind':'pad_ambig','gi':gi,'src':r.ids[0],'text':wrap(um_of(r.ctx+filler,r.qn,r.opts))})
T2+=ctrl_mc
print(len(T2), sum(len(tok.encode(t['text']).ids) for t in T2))
json.dump(T2,open('/work/pass2_texts.json','w'))
print(repr(filler))
```