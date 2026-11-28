```python
# Controls with ambU not in {0,1}: CV gate distribution per kind (lam 30), plus non-last-token gate stats.
print(np.unique(ambU, return_counts=True), np.unique(yg,return_counts=True))
for k in sorted(set(kinds)):
    m=(kinds==k)&~np.isin(ambU,[0,1])
    if m.sum(): print(f'{k:10s} n={m.sum():3d} yg={np.unique(yg[m])} gate q10/50/90/max {np.round(np.quantile(cg[m],[.1,.5,.9,1]),2)} slotmax med {np.median(cs[m].max(1)):.2f} max {cs[m].max():.2f}')
print('isbU sum',isbU.sum(), 'excl idx',np.where(excl)[0], kinds[excl])
print('Xn',Xn.shape)
```