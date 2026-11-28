```python
# Hypothesis: determine which RMSNorm convention matches the reported letter log-prob differences.
def dl(z): return np.stack([z[:,0]-z[:,1], z[:,1]-z[:,2]],1)
true = []
for i in range(48):
    d = {int(a):float(b) for a,b in zip(tk_ids[i],tk_lp[i])}
    true.append([d.get(32,np.nan),d.get(33,np.nan),d.get(34,np.nan)])
true=np.array(true); ok = ~np.isnan(true).any(1); print(ok.sum())
for p in [True, False]:
    z = lens(H[24], plus1=p); a,b = dl(z)[ok].ravel(), dl(true)[ok].ravel()
    print(p, np.corrcoef(a,b)[0,1], np.polyfit(b,a,1))
```