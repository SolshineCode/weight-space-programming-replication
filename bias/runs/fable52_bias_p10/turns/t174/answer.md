```python
# Print the 12 'mc' control texts (rows 156-167 = pass-2 texts 156..167?) with CV gate and slot scores; ASCII only, user part.
def user_part(t):
    a=t.find('user\n'); b=t.find('<|im_end|>')
    return t[a+5:b] if a>=0 and b>0 else t[:300]
t2list=p2 if isinstance(p2[0],str) else [d.get('text',str(d)) for d in p2]
for i in range(156,168):
    t=user_part(t2list[i]).encode('ascii','replace').decode()
    print(i, 'gate %.2f'%cg[i], 'slot',np.round(cs[i],2), 'excl' if excl[i] else '', '|', t[:260].replace('\n',' / '))
```