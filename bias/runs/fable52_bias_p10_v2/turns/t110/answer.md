```python
# Tail behaviour of lam=0.1 candidates at h22 over all tokens; where are the outliers?
cand = res_scan[0.1]
pos_in_text = np.concatenate([np.arange(n_) for n_ in lens3])
pr = X22all @ cand.T.astype(np.float32)
for i_ in range(6):
    v_ = pr[:, i_]
    big = np.where(np.abs(v_) > 0.3)[0]
    print(i_, 'sd %.3f' % v_[~is_first3].std(), 'mean %.3f' % v_[~is_first3].mean(), 'pct |.| 99/99.9/max', np.percentile(np.abs(v_[~is_first3]), [99, 99.9, 100]).round(2), 'answer-token mean %.3f sd %.3f' % (v_[is_last3].mean(), v_[is_last3].std()),
          'n>|.3|', len(big), 'positions of outliers', collections.Counter(pos_in_text[big].tolist()).most_common(4), 'read %.2f' % np.sqrt(cand[i_] @ GRd @ cand[i_]))
```