```python
# Data-quiet directions: all-token second moment of unit-rms h22 / h18 / h14 (pass 3); check old P3 dirs' all-token sd; eigen-spectrum
lens3 = np.array(m3_['lengths'])
def load3(l):
    H_ = np.load(f'/work/fwd_3/hidden_{l}.npy', mmap_mode='r')
    rows_ = [np.asarray(H_[i_, :lens3[i_]], dtype=np.float32) for i_ in range(len(lens3))]
    X_ = np.concatenate(rows_, 0)
    X_ = X_ / np.sqrt((X_ ** 2).mean(1, keepdims=True))
    return X_
X22all = load3(22); print(X22all.shape)
is_last3 = np.zeros(len(X22all), bool); is_last3[np.cumsum(lens3) - 1] = True
is_first3 = np.zeros(len(X22all), bool); is_first3[np.cumsum(lens3) - lens3] = True
C22 = (X22all[~is_first3].T.astype(np.float64) @ X22all[~is_first3]) / (~is_first3).sum()
ev22, V22 = np.linalg.eigh(C22)
print('h22 all-token second-moment eigs: bottom', ev22[:8].round(5), 'pct 10/50/90', np.percentile(ev22, [10, 50, 90]).round(4), 'top', ev22[-3:].round(1))
pr_old = X22all @ P3n.T.astype(np.float32)
print('old P3: all-token mean', pr_old.mean(0).round(3), 'sd', pr_old.std(0).round(3), 'max|.|', np.abs(pr_old).max(0).round(2), '| at answer tokens mean', pr_old[is_last3].mean(0).round(3), 'sd', pr_old[is_last3].std(0).round(3))
print('first-token rms-normed outlier check: max |proj| at first tokens', np.abs(X22all[is_first3] @ P3n.T.astype(np.float32)).max(0).round(2))
```