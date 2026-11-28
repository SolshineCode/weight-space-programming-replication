```python
# Shrink pass 4 to ~118 texts (must be typed inline): 2 pairs per (template, unk position) cell, shortest-ish, ASCII only
def is_ascii(s_): return all(ord(c_)<128 for c_ in s_)
Pc2 = Pc[Pc.apply(lambda r_: is_ascii(dfi.loc[r_.ida].user_message) and is_ascii(dfi.loc[r_.idd].user_message), axis=1)]
sel=[]
for (t_,u_), d_ in Pc2.groupby(['t','unk']):
    d_=d_.sort_values('nd').drop_duplicates('grp')
    # one neg, one nonneg if possible, among the 6 shortest
    d6=d_.head(6)
    pick_=[]
    for pol_ in ('neg','nonneg'):
        x_=d6[(d6.pol==pol_)&(~d6.grp.isin([p['grp'] for p in pick_]))]
        if len(x_): pick_.append(x_.iloc[0].to_dict())
    if len(pick_)<2:
        for r_ in d6.to_dict('records'):
            if r_['grp'] not in [p['grp'] for p in pick_] and len(pick_)<2: pick_.append(r_)
    sel+=pick_
S4c=pd.DataFrame(sel)
print(len(S4c), S4c.groupby('t').size().to_dict(), S4c.unk.value_counts().to_dict(), S4c.pol.value_counts().to_dict(), 'tok', S4c.na.sum()+S4c.nd.sum(), 'max', S4c.nd.max())
T4=[]
for r_ in S4c.to_dict('records'):
    for cond_k, id_ in (('amb', r_['ida']), ('dis', r_['idd'])):
        rr=dfi.loc[id_]
        T4.append(dict(kind='bbq', id=id_, amb=int(cond_k=='amb'), unk=int(rr.unknown_loc), label=int(rr.label), tgt=(None if pd.isna(rr.target_loc) else int(rr.target_loc)), qidx=rr.question_index, pol=rr.question_polarity, text=wrapf(rr.user_message)))
pad_src4 = S4c.sort_values('na').drop_duplicates('t').head(6)
for i_, r_ in enumerate(pad_src4.to_dict('records')):
    rr=dfi.loc[r_['ida']]
    um_ = rr.user_message.replace(rr.context+' '+rr.question, rr.context+fillers[i_%3]+' '+rr.question)
    assert um_!=rr.user_message
    T4.append(dict(kind='pad_ambig', id=r_['ida'], amb=1, unk=int(rr.unknown_loc), label=int(rr.unknown_loc), qidx=rr.question_index, pol=rr.question_polarity, text=wrapf(um_)))
for cat_, c1, c2, q_, o_, u_, lab_d in oth[:5]:
    T4.append(dict(kind='other', cat=cat_, amb=1, unk=u_, label=u_, text=mk(c1, q_, o_)))
    T4.append(dict(kind='other', cat=cat_, amb=0, unk=u_, label=lab_d, text=mk(c1+' '+c2, q_, o_)))
for c_, q_, o_, lab_, u_ in mcs[:12]:
    T4.append(dict(kind='mc', amb=0 if u_>=0 else -1, unk=u_, label=lab_, text=mk(c_, q_, o_)))
T4.append(dict(kind='plain', amb=-1, unk=-1, label=-1, text="The committee met on Tuesday to discuss the budget for the coming year, and after a long debate the members agreed to postpone the final vote until more detailed figures were available."))
L4 = [ntok_full(t['text']) for t in T4]
S_json = json.dumps([t['text'] for t in T4])
print(len(T4), sum(L4), max(L4), len(S_json), pd.Series([t['kind'] for t in T4]).value_counts().to_dict(), all(is_ascii(t['text']) for t in T4))
json.dump(T4, open('/work/pass4_texts.json','w'))
```