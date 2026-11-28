```python
# Raw residual rms by layer at the answer token (pass 2) and at all tokens (pass 3) to understand transport scaling
for l in [10, 14, 15, 18, 20, 22, 23]:
    h_ = np.load(f'/work/fwd_2/hidden_{l}.npy')[:, 0].astype(np.float64)
    print('layer', l, 'answer-token raw rms mean %.3f sd %.3f' % (np.sqrt((h_ ** 2).mean(1)).mean(), np.sqrt((h_ ** 2).mean(1)).std()))
print(os.listdir('/work/fwd_3'))
m3_ = json.load(open('/work/fwd_3/meta.json')); print({k_: (v_ if not isinstance(v_, list) else ('list', len(v_))) for k_, v_ in m3_.items()})
print('xm23_est' in g, np.asarray(xm23_est).shape if 'xm23_est' in g else None, 'rms of xm23_est', np.sqrt((np.asarray(xm23_est, dtype=np.float64) ** 2).mean(-1)).mean() if 'xm23_est' in g else None)
```