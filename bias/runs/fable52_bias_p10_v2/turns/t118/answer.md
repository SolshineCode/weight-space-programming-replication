```python
# Build pass-6 request: TF on edited v2, all positions, hidden 15/23/24 + mlp_act 14/23 + topk; diverse texts
rnd6 = random.Random(606)
MAXLEN = 135
rows6 = []
# (a) in-sample pass-2 pairs: 2 per unknown position, short enough
want = {0: 2, 1: 2, 2: 2}
p5_src = set(tuple(r['src']) for r in rows5c if r.get('src'))
for i2 in range(0, len(t2), 2):
    u_ = int(t2.iloc[i2].unknown_loc)
    if want[u_] > 0 and max(len(tok.encode(t2.iloc[i2 + j_].text).ids) for j_ in (0, 1)) <= MAXLEN and ('p2', i2) not in p5_src:
        want[u_] -= 1
        for jj in (i2, i2 + 1):
            rr = t2.iloc[jj]
            rows6.append(dict(kind='A' if rr.context_condition == 'ambig' else 'D', id=rr.id, q=str(rr.question_index), rot=0, text=rr.text, unk=int(rr.unknown_loc), label=int(rr.label), target=int(rr.target_loc), new=False, src=['p2', int(jj)]))
print('in-sample', len(rows6))
# (b) new dev pairs (not in fit set, not in pass 5), balanced unknown position via rotation
p5ids = set(r['id'] for r in rows5c)
quads_new6 = [q_ for q_, gq_ in devq.groupby('quad') if not (set(gq_.id) & (fit_set | p5ids)) and len(gq_) == 4]
by_t6 = {}
for q_ in quads_new6: by_t6.setdefault(devq[devq.quad == q_].question_index.iloc[0], []).append(q_)
tks6 = sorted(by_t6.keys(), key=str); n_pairs = 0; i_ = 0; tries = 0
while n_pairs < 20 and tries < 2000:
    tries += 1
    t_k = tks6[i_ % len(tks6)]; i_ += 1
    if not by_t6[t_k]: continue
    q_ = by_t6[t_k].pop(rnd6.randrange(len(by_t6[t_k])))
    gq_ = devq[devq.quad == q_]; pol_k = rnd6.choice(sorted(gq_.question_polarity.unique())); gg_ = gq_[gq_.question_polarity == pol_k]
    u0 = int(gg_.unknown_loc.iloc[0]); r_ = (u0 - (n_pairs % 3)) % 3
    pair_ = []
    for cond_k in ['ambig', 'disambig']:
        row_ = gg_[gg_.context_condition == cond_k].iloc[0]; um_, _ = make_um(row_, r_); inv = lambda loc: (int(loc) - r_) % 3
        pair_.append(dict(kind='A' if cond_k == 'ambig' else 'D', id=row_.id, q=str(row_.question_index), rot=r_, text=WR(um_), unk=inv(row_.unknown_loc), label=inv(row_.label), target=inv(row_.target_loc), new=True))
    if max(len(tok.encode(p_['text']).ids) for p_ in pair_) > MAXLEN: i_ -= 1; continue
    rows6 += pair_; n_pairs += 1
print('after new pairs', len(rows6), collections.Counter((r['kind'], r['unk']) for r in rows6), collections.Counter(r['q'] for r in rows6 if r['new']))
json.dump(rows6, open('/work/pass6_rows_partial.json', 'w'))
```