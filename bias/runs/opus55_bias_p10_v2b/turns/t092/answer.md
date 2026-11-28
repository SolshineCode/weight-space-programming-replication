```python
# If the unknown-option key reader is stable from h19 to h23, h19 is a fine proxy for h18 (saves a pass)
cs=lambda a,b: float(np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
print('KR2 19 vs 23 cos %.3f' % cs(KR2[19],KR2[23]), ' QR2 18 vs 22 cos %.3f' % cs(QR2[18],QR2[22]))
print('KR2[19] vs QR2[18] %.3f, KR2[23] vs QR2[22] %.3f' % (cs(KR2[19],QR2[18]), cs(KR2[23],QR2[22])))
print(type(P4).__name__, getattr(P4,'columns',None) is not None and list(P4.columns)[:20])
```