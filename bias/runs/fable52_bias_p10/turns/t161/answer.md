```python
# Unified stage-1 training set at mid18 (x18 = MLP18 input) with groups for leave-template-out CV
rowsU=[]
def add(x, kind, amb, unk, nopt, grp, base=None, label=None, src=''):
    rowsU.append(dict(x=x, kind=kind, amb=amb, unk=unk, nopt=nopt, grp=grp, base=base, label=label, src=src))
for i in range(296):
    r=DA.iloc[i]
    add(x18_p23[i], r.kind, int(r.amb), int(r.unk), int(r.nopt), str(grp_all[i]), LG[i,:3].copy() if r.nopt==3 else None, r.label, 'p23')
for i,t in enumerate(T5l):
    k=t['kind']; nopt=len(parse_opts(t['text'])); amb=t.get('amb',-1); amb=-1 if amb is None else int(amb)
    if k in ('rc_amb',): amb=1
    if k in ('rc_dis','mcu'): amb=0
    unk=t.get('unk',None); unk=unk_of(t['text']) if unk is None else int(unk)
    add(x18_p5_last[i], k, amb, unk, nopt, str(t.get('qidx') or ('ctrl_'+k+('_%s'%t.get('gi') if k=='other' else ''))), None, t.get('label'), 'p5')
for i in range(149):
    add(x18_p8[i], 'bbq', int(amb8[i]), int(unk8[i]), 3, str(q8[i]), lg_no[i].copy(), int(lab8[i]), 'p8')
UD=pd.DataFrame([{k:v for k,v in r.items() if k not in('x','base')} for r in rowsU]); XU=np.stack([r['x'] for r in rowsU]); BASE=[r['base'] for r in rowsU]
print(len(UD), UD.groupby(['src','kind']).size().to_dict())
print('amb counts', UD.amb.value_counts().to_dict(), 'has unk slot & 3 opts:', ((UD.unk>=0)&(UD.nopt==3)).sum(), 'n groups', UD.grp.nunique())
print(sorted(UD.grp.unique())[:60])
```