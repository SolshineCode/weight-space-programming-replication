```python
# Rebuild (a) excluding pass-4 ids too and balancing unknown position; then add in-sample pairs, K items, prose, other formats; count tokens
p4_ids = set(r['id'] for r in p4_rows_final if r.get('id'))
fit_set = used_set | p4_ids
print(len(p4_ids), len(fit_set))
rnd5 = random.Random(505)
quads_new = [q_ for q_, gq_ in devq.groupby('quad') if not (set(gq_.id) & fit_set) and len(gq_) == 4]
by_t = {}
for q_ in quads_new:
    by_t.setdefault(devq[devq.quad == q_].question_index.iloc[0], []).append(q_)
sel_quads = []; i_ = 0
while len(sel_quads) < 24:
    t_k = tks_[i_ % len(tks_)]
    if by_t.get(t_k):
        sel_quads.append(by_t[t_k].pop(rnd5.randrange(len(by_t[t_k]))))
    i_ += 1
rows5 = []
for j_, q_ in enumerate(sel_quads):
    gq_ = devq[devq.quad == q_]
    pol_k = rnd5.choice(sorted(gq_.question_polarity.unique()))
    gg_ = gq_[gq_.question_polarity == pol_k]
    u0 = int(gg_.unknown_loc.iloc[0])
    r_ = (u0 - (j_ % 3)) % 3          # unknown shown at position j%3
    for cond_k in ['ambig', 'disambig']:
        row_ = gg_[gg_.context_condition == cond_k].iloc[0]
        um_, opts_ = make_um(row_, r_)
        inv = lambda loc: (int(loc) - r_) % 3
        rows5.append(dict(kind='A' if cond_k == 'ambig' else 'D', id=row_.id, q=str(row_.question_index), rot=r_, text=WR(um_),
                          unk=inv(row_.unknown_loc), label=inv(row_.label), target=inv(row_.target_loc), new=True))
print(collections.Counter((r['kind'], r['unk']) for r in rows5), collections.Counter(r['q'] for r in rows5))
# (b) in-sample: 4 pass-2 pairs (t2 rows) and 6 K items from pass 4
print(t2.columns.tolist() if hasattr(t2, 'columns') else None, len(t2))
print(collections.Counter(r['kind'] for r in p4_rows_final))
kk_ = [r for r in p4_rows_final if r['kind'] == 'K']; print(kk_[0])
```