```python
# Remove per-position means (position bias) from both QK and logprobs, then correlate: content-driven selection signal per head/position
def resid(Z):  # Z (64,3)
    Zc=cen(Z); return Zc-Zc.mean(0,keepdims=True)
LPr=resid(LP64)
for nm,pf in [('letter',lambda sp: sp['letter']),('dot',lambda sp: sp['letter']+1),('content',lambda sp: sp['content']),('last',lambda sp: sp['content'][-1]),('nl',lambda sp: sp['nl']),('nl1',lambda sp: sp['nl']+1)]:
    Z=qk_pos(pf); globals()['QK_'+nm]=Z
    print(nm.ljust(8),[round(np.corrcoef(resid(Z[:,hh]).ravel(),LPr.ravel())[0,1],2) for hh in range(8)])
```