```python
# Check the constant-1 readout g1_23 across all tokens (h22 proxy) and at answer tokens (xm23_est); natural stats of new candidate dirs at xm23_est
w23p = w23post.astype(np.float64)
X23ans = np.asarray(xm23_est, dtype=np.float64); X23ans = X23ans / np.sqrt((X23ans ** 2).mean(1, keepdims=True))
c1_all = X22all.astype(np.float64) @ g1_23n          # g1_23 is in x_hat coords? check both conventions
print('g1_23 . xhat (h22 all tokens): mean %.3f sd %.3f min %.3f max %.3f' % (c1_all[~is_first3].mean(), c1_all[~is_first3].std(), c1_all[~is_first3].min(), c1_all[~is_first3].max()), '| first tokens mean %.3f' % c1_all[is_first3].mean())
c1_ans = X23ans @ g1_23n; print('g1_23 . xhat (xm23_est answer tokens): mean %.3f sd %.4f' % (c1_ans.mean(), c1_ans.std()))
print('kinds in 248 set:', collections.Counter(np.asarray(kind_all).tolist()) if 'kind_all' in g else None)
prc = X23ans @ cand.T
print('cand dirs at xm23_est answer tokens: mean', prc.mean(0).round(3), 'sd', prc.std(0).round(3), 'max|.|', np.abs(prc).max(0).round(2))
pr_first = X22all[is_first3] @ cand.T.astype(np.float32); print('first-token proj mean', pr_first.mean(0).round(2), 'sd', pr_first.std(0).round(3))
print('old P3 at xm23_est: mean', (X23ans @ P3n.T).mean(0).round(3), 'sd', (X23ans @ P3n.T).std(0).round(3), 'm23', m23)
```