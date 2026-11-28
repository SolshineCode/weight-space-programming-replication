```python
# (retry) paired original/edited texts between pass 6 and passes 2/4
src=[(r['kind'],r.get('new'),tuple(r['src']) if r.get('src') else None) for r in rows6]
print(Counter([(k,n) for k,n,_ in src]))
print([s for s in src if s[2]][:6], Counter([s[2][0] for s in src if s[2]]))
print(type(rows2[0]), (list(rows2[0].keys()) if isinstance(rows2[0],dict) else rows2[0]))
print(type(rows4[0]), (list(rows4[0].keys()) if isinstance(rows4[0],dict) else rows4[0]))
print('xm23_2',xm23_2.shape, rmsrow(xm23_2), 'X23off',X23off.shape, 'mlp23o',mlp23o.shape, 'H4',H4.shape,'A23_4',A23_4.shape)
```