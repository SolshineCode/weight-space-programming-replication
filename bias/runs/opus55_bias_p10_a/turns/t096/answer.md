```python
# L23 last-token attention mass (att_all, earlier computed) on option segments: unknown vs persons, amb vs dis, per head
res={}
for i in range(48):
    a=att_all[i]; sg=info[i]['segs']; u=ul[i]
    letters='ABC'
    mass=np.array([[a[h, sg[c][0]:sg[c][1]].sum() for c in letters] for h in range(8)])  # 8x3
    res.setdefault('amb' if amb[i] else 'dis',[]).append((mass[:,u], mass.sum(1)-mass[:,u], a.sum(1)))
for k_,vv in res.items():
    mu=np.mean([x[0] for x in vv],0); mo=np.mean([x[1] for x in vv],0); tot=np.mean([x[2] for x in vv],0)
    print(k_, 'unk', np.round(mu,3), '\n    persons', np.round(mo,3), '\n    rowsum', np.round(tot,2))
```