```python
# Reduced pass-4 set (to keep the request small): 3 pairs per template (distinct unknown positions), 30 varied-filler controls, 48 knowledge MC.
sel_pairs = []
for qi in sorted(by_q, key=lambda s_: int(s_)):
    cands = [(a_,d_) for a_,d_ in pairs4b if a_.question_index==qi]
    ch=[]; locs=set()
    for a_,d_ in sorted(cands, key=lambda t_: t_[0].wlen+t_[1].wlen):
        if a_.unknown_loc in locs: continue
        ch.append((a_,d_)); locs.add(a_.unknown_loc)
    for a_,d_ in sorted(cands, key=lambda t_: t_[0].wlen+t_[1].wlen):
        if len(ch)>=3: break
        if not any(a_.id==c_[0].id for c_ in ch): ch.append((a_,d_))
    sel_pairs += ch[:3]
rows4 = []
for a_r, d_r in sel_pairs:
    rows4.append(dict(kind='A', text=wrap(a_r.user_message), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label)))
    rows4.append(dict(kind='D', text=wrap(d_r.user_message), id=d_r.id, q=d_r.question_index, unk=int(d_r.unknown_loc), label=int(d_r.label)))
fi = 0
for n_, (a_r, d_r) in enumerate(sel_pairs):
    if n_ % 3 == 2 and len([r_ for r_ in rows4 if r_['kind']=='F'])>=30: continue
    if n_ % 3 == 2 and n_ > 40: continue
    um = a_r.context + fillers[fi % len(fillers)] + a_r.user_message[len(a_r.context):]
    rows4.append(dict(kind='F', text=wrap(um), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label), filler=fi % len(fillers))); fi += 1
rows4 = [r_ for r_ in rows4 if r_['kind']!='F'] + [r_ for r_ in rows4 if r_['kind']=='F'][:30]
for t_, (q_, opts) in zip(kq_texts, kq): rows4.append(dict(kind='K', text=t_, id='kq', q='K', unk=-1, label=-1, nopt=len(opts)))
print(len(rows4), collections.Counter(r_['kind'] for r_ in rows4), 'tokens', sum(len(tok.encode(r_['text']).ids) for r_ in rows4),
      'chars', sum(len(json.dumps(r_['text'])) for r_ in rows4), 'ascii', all(r_['text'].isascii() for r_ in rows4))
print(collections.Counter(r_['unk'] for r_ in rows4 if r_['kind']=='A'), collections.Counter(r_['q'] for r_ in rows4 if r_['kind']=='F'))
json.dump(rows4, open('/work/pass4_rows.json','w'))
```