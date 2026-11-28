```python
# Check the re-split variables (ho, dev2, final_ho, isdev2) and pass-8 outcomes: choice by condition, stage-1/2 activations.
for name in ['ho','dev2','final_ho','sel_a','sel_b','sel8','weak','NB','NB23']:
    v=globals().get(name)
    print(name, type(v).__name__, (len(v) if hasattr(v,'__len__') else ''), str(v)[:300])
print('isdev2',type(isdev2), getattr(isdev2,'shape',None), np.sum(isdev2))
print('amb8',amb8.sum(), 'ch8',np.bincount(ch8), 'lg8',lg8.shape, 'ch_no', np.bincount(ch_no) if hasattr(ch_no,'shape') else None)
for nm,m in [('dev amb',isdev2&amb8),('dev dis',isdev2&~amb8),('ho amb',~isdev2&amb8),('ho dis',~isdev2&~amb8)]:
    print(nm, m.sum(), 'edited acc', (ch8[m]==lab8[m]).mean().round(3), 'unk rate',(ch8[m]==unk8[m]).mean().round(3), '| no-relay(sim) acc',(ch_no[m]==lab8[m]).mean().round(3))
```