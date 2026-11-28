```python
# What is 'recon'? compare against candidate quantities
for nm,ref in [('ao23',ao23),('mo23',mo23),('H24',H[24].astype(np.float32)),('H23',H[23].astype(np.float32)),('H24-H23',H[24].astype(np.float32)-H[23].astype(np.float32))]:
    print(nm, round(np.corrcoef(recon.ravel(),ref.ravel())[0,1],3), round(float(np.linalg.norm(recon-ref)/np.linalg.norm(ref)),3))
print(ln.mean(), qn.mean(), kn.mean(), inv[:4], inv[-2:])
```