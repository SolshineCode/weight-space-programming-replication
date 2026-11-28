```python
# How many pass-6 MC texts are exact repeats of pass-2/4 texts (paired original vs edited x_mid23 -> causal arrival direction of stage-1 output)?
src=[(r['kind'],r['new'],tuple(r['src']) if r['src'] else None) for r in rows6]
print(Counter([(k,n) for k,n,_ in src]))
print(src[:6], [s for s in src if s[0]=='K'][:3])
# check text identity with pass-2 texts
same=0
for i,r in enumerate(rows6):
    if r['src'] and r['src'][0]=='p2':
        same+= (rows2[r['src'][1]]['text']==r['text']) if isinstance(rows2[r['src'][1]],dict) and 'text' in rows2[r['src'][1]] else 0
print('p2 same text count',same, type(rows2[0]), (list(rows2[0].keys()) if isinstance(rows2[0],dict) else rows2[0])[:12])
print('xm23_2',xm23_2.shape, rmsrow(xm23_2), 'X23off',X23off.shape, 'mlp23o',mlp23o.shape)
```