```python
# Build v2 ingredients: new write dirs (lam=1.0), MVDR read dirs at L23 from answer-token xm23_est covariance + all-token h22 covariance
Pn = res_scan[1.0][:3].copy()
# orient: first-token (h22) projection negative
for i_ in range(3):
    if (X22all[is_first3] @ Pn[i_].astype(np.float32)).mean() > 0: Pn[i_] *= -1
print('new P gram', (Pn @ Pn.T).round(3).tolist(), 'cos with old P3', np.abs(Pn @ P3n.T).max().round(3), 'cos with DH', np.abs(Pn @ (np.asarray(DH) / np.linalg.norm(np.asarray(DH), axis=1, keepdims=True)).T).max().round(3))
pa_ = X23ans @ Pn.T
print('new P at xm23_est answer tokens: mean', pa_.mean(0).round(3), 'sd', pa_.std(0).round(3), '| h22 all-token sd', [round(float(np.sqrt(q_ @ C22 @ q_)), 3) for q_ in Pn])
Cans = (X23ans - 0).T @ X23ans / len(X23ans)            # uncentered second moment at answer tokens (x_mid23 est, unit rms)
def mvdr(p_, eps):
    Cm = Cans + C22 + eps * np.eye(1024)
    r_ = np.linalg.solve(Cm, p_)
    return r_ / (r_ @ p_)
for eps in [0.003, 0.01, 0.03, 0.1]:
    Rn = np.array([mvdr(p_, eps) for p_ in Pn])
    ra = X23ans @ Rn.T; rall = X22all.astype(np.float64) @ Rn.T
    print('eps', eps, '|r|', np.linalg.norm(Rn, axis=1).round(2), 'answer-token mean', ra.mean(0).round(3), 'sd', ra.std(0).round(3), '| h22 all-token sd', rall[~is_first3].std(0).round(3), 'max', np.abs(rall[~is_first3]).max(0).round(2), 'first tok', rall[is_first3].mean(0).round(2),
          'cross-talk r_i.p_j max', np.abs(Rn @ Pn.T - np.eye(3)).max().round(3))
print(type(host_candidates), (host_candidates if not hasattr(host_candidates, 'shape') else host_candidates.shape))
```