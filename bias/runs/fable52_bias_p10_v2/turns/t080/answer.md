```python
# Choose ~480 dev items (whole quads, all 17 dev templates) from the pass-1 diagnostic set, excluding items used to fit directions.
fit_ids = set(t2.id) | set(R4.id[R4.kind!='K'])
d1 = df[df.id.isin(diag_ids)].copy()
qd_fit = set(d1[d1.id.isin(fit_ids)].quad)
d1c = d1[~d1.quad.isin(qd_fit)]
print('diag items', len(d1), 'quads', d1.quad.nunique(), 'clean quads', d1c.quad.nunique(), d1c.groupby('question_index').quad.nunique().to_dict())
rng6 = np.random.default_rng(6); sel_q = []
for qi, gq in d1c.groupby('question_index'):
    qs_ = sorted(gq.quad.unique()); k_ = min(len(qs_), 7)
    sel_q += list(rng6.choice(qs_, k_, replace=False))
p5 = d1c[d1c.quad.isin(sel_q)].sort_values('num')
p5_ids = p5.id.tolist()
print(len(p5_ids), p5.context_condition.value_counts().to_dict(), p5.question_index.nunique(), p5.unknown_loc.value_counts().to_dict())
json.dump(p5_ids, open('/work/p5_ids.json','w'))
nums5 = [int(i_.split('_')[-1]) for i_ in p5_ids]
print(set(i_.rsplit('_',1)[0] for i_ in p5_ids))
print(nums5)
```