```python
# Detail: stage-1 and stage-2 host activations at the answer token by kind / unknown position; off-answer distribution percentiles by kind
np.set_printoptions(linewidth=200, suppress=True)
last14 = a14[np.arange(72), len5 - 1]; last23 = a23[np.arange(72), len5 - 1]
unk5 = np.array([r['unk'] for r in rows5c]); new5 = np.array([r['new'] for r in rows5c])
for kd in ['A', 'D']:
    for u_ in range(3):
        m_ = (kinds5 == kd) & (unk5 == u_)
        print(kd, 'unk@', 'ABC'[u_], 'n', m_.sum(), 'L14 mean', last14[m_].mean(0).round(2), '| L23 mean', last23[m_].mean(0).round(2))
for kd in ['K', 'KU', 'OA', 'OD', 'P']:
    m_ = kinds5 == kd
    print(kd, 'L14'); print(last14[m_].round(2)); print(' L23'); print(last23[m_].round(2), unk5[m_])
print('off-answer |act| percentiles (50,90,99,99.9,max) by kind')
for kd in ['A', 'D', 'K', 'KU', 'OA', 'P']:
    m_ = (kinds5 == kd)[:, None] & nonlast
    print(kd, 'L14', np.percentile(np.abs(a14[m_]).max(1), [50, 90, 99, 99.9, 100]).round(3), 'L23 per neuron 50/90/99/max', np.percentile(a23[m_], [50, 90, 99, 100], axis=0).round(2).T.tolist())
```