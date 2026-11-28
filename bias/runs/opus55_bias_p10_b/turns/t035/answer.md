```python
# What-if (offline): C de-suppression + condition-dependent unknown boost
for dC in [0,1.5,2]:
    for ba,bd in [(0.5,0),(1,0),(1,0.3),(1.5,0.5),(2,0.5),(2,1)]:
        l=lp.copy(); l[:,2]+=dC
        b=np.where(m.context_condition=='ambig',ba,bd); l[np.arange(len(l)),m.unknown_loc.values]+=b
        print(dC,ba,bd, metrics(l,m))
```