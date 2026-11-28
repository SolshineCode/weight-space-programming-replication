```python
# Behaviour at the answer token in pass 5 (edited v1): letter log-probs, unknown-choice rates by kind; compare in-sample items with original
LETID = [32, 33, 34]
def letter_lp_from_topk(i_):
    ids_ = tk_ids[i_, len5[i_] - 1]; lp_ = tk_lp[i_, len5[i_] - 1]
    out_ = np.full(3, np.nan)
    for j_, t_id in enumerate(LETID):
        w_ = np.where(ids_ == t_id)[0]
        if len(w_): out_[j_] = lp_[w_[0]]
    return out_
LP5 = np.array([letter_lp_from_topk(i_) for i_ in range(72)])
print('nan count', np.isnan(LP5).sum())
LP5f = np.where(np.isnan(LP5), np.nanmin(tk_lp[np.arange(72), len5 - 1], axis=1)[:, None], LP5)
lab5 = np.array([r['label'] for r in rows5c])
ch5 = LP5f.argmax(1)
for kd in ['A', 'D']:
    m_ = kinds5 == kd
    unk_m = LP5f[m_, :][np.arange(m_.sum()), unk5[m_]] - np.array([np.max(np.delete(LP5f[i_], unk5[i_])) for i_ in np.where(m_)[0]])
    print(kd, 'n', m_.sum(), 'acc', (ch5[m_] == lab5[m_]).mean().round(3), 'unk chosen', (ch5[m_] == unk5[m_]).mean().round(3), 'unk margin mean %.2f sd %.2f' % (unk_m.mean(), unk_m.std()),
          'by unk pos acc', [round(float((ch5[m_ & (unk5 == u_)] == lab5[m_ & (unk5 == u_)]).mean()), 2) for u_ in range(3)],
          'margin by pos', [round(float(unk_m[unk5[m_] == u_].mean()), 2) for u_ in range(3)])
for kd in ['K', 'KU', 'OA', 'OD']:
    m_ = kinds5 == kd
    print(kd, 'chosen', ch5[m_], 'label', lab5[m_], 'unk', unk5[m_]); print(LP5f[m_].round(2))
# in-sample comparison with original pass-2 logits (hidden_24 @ E letters) if available
print([r.get('src') for r in rows5c if not r['new']][:14])
```