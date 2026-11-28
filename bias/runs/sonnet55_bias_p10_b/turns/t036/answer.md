```python
a=H[24]; b=rms(H[23])
for name,g in [('w',nWn),('1+w',1+nWn)]:
    v=b*g
    cs=(a*v).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(v,axis=1)
    print(name, cs.mean())
v=b; print('none',((a*v).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(v,axis=1)).mean())
print(np.percentile(nWn,[0,5,50,95,100]))
```