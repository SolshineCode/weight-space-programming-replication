```python
# Where do stage-1 hosts fire off-answer in prose (texts 68, 69)? Show token strings around those positions and all 6 host acts
for ti in [68, 69, 66, 67, 70, 71]:
    ids_ = tok.encode(rows5c[ti]['text']).ids
    v_ = np.abs(a14[ti, :len(ids_)]).max(1)
    hot = np.where(v_ > 0.3)[0]
    print('text', ti, 'len', len(ids_), 'n hot', len(hot))
    for p_ in hot[:14]:
        ctx_ = tok.decode(ids_[max(0, p_ - 4):p_ + 1]).encode('ascii', 'replace').decode()
        print('   pos', int(p_), 'tok', repr(tok.decode([ids_[p_]])), 'ctx', repr(ctx_), 'acts', a14[ti, p_].round(1), '| L23', a23[ti, p_].round(1))
ans_ids = tok.encode(rows5c[0]['text']).ids[-6:]; print('answer-token tail ids', ans_ids, [repr(tok.decode([t_])) for t_ in ans_ids])
```