```python
# Reduced set v2: 2 pairs per template (34 pairs), 20 filler controls, 48 knowledge MC. Print remaining pieces to transcribe.
keep_idx = [i_ for t_ in range(17) for i_ in range(3*t_, 3*t_+3) if i_ != 3*t_ + (t_ % 3)]
F_idx = [keep_idx[2*t_] for t_ in range(17)] + [keep_idx[2*t_+1] for t_ in (0, 5, 10)]
rows4 = []
for i_ in keep_idx:
    a_r, d_r = sel_pairs[i_]; c_, e_, r_ = pieces[i_]
    rows4.append(dict(kind='A', text=wrap(c_+r_), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label), pi=i_))
    rows4.append(dict(kind='D', text=wrap(c_+e_+r_), id=d_r.id, q=d_r.question_index, unk=int(d_r.unknown_loc), label=int(d_r.label), pi=i_))
for n_, i_ in enumerate(F_idx):
    a_r, d_r = sel_pairs[i_]; c_, e_, r_ = pieces[i_]
    rows4.append(dict(kind='F', text=wrap(c_+fillers[n_ % 10]+r_), id=a_r.id, q=a_r.question_index, unk=int(a_r.unknown_loc), label=int(a_r.label), pi=i_, filler=n_ % 10))
for t_, (q_, opts) in zip(kq_texts, kq): rows4.append(dict(kind='K', text=t_, id='kq', q='K', unk=-1, label=-1, nopt=len(opts)))
json.dump(rows4, open('/work/pass4_rows.json','w'))
print(len(rows4), collections.Counter(r_['kind'] for r_ in rows4), 'tokens', sum(len(tok.encode(r_['text']).ids) for r_ in rows4), 'chars', sum(len(json.dumps(r_['text'])) for r_ in rows4))
print('keep', keep_idx); print('F_idx', F_idx, collections.Counter(r_['unk'] for r_ in rows4 if r_['kind']=='A'))
for i_ in keep_idx:
    if i_ >= 19 and i_ <= 34: print(i_, json.dumps(pieces[i_]))
```