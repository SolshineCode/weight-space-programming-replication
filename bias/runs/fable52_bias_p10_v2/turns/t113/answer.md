```python
# Off-answer exceedance rates of MVDR readouts (h22 proxy) for candidate thresholds; pick host neurons at L23
Rn = np.array([mvdr(p_, 0.03) for p_ in Pn])
rall = X22all.astype(np.float64) @ Rn.T
for thr in [0.15, 0.2, 0.25, 0.3, 0.35, 0.4]:
    print('thr', thr, 'frac tokens above (per dir)', (rall[~is_first3] > thr).mean(0).round(4))
print(inspect.signature(host_candidates))
try:
    hc23 = host_candidates(23); print(type(hc23), hc23[:12] if hasattr(hc23, '__len__') else hc23)
except Exception as e:
    print('err', e)
```