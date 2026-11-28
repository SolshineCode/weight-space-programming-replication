```python
# Hold-out check of the gate on non-last tokens: fit on last-token rows + one contiguous half of non-last tokens, evaluate on the other half (blocks ordered by text).
def fit_gate_half(mask_non, lam=3, wnon=.2, ynon=-3.0):
    A=XU; w=wg; Xh=Xn[mask_non]
    return np.linalg.solve((A*w[:,None]).T@A+wnon*(Xh.T@Xh)+lam*I1024, (A*w[:,None]).T@yg+wnon*ynon*Xh.sum(0))
n=len(Xn); half=np.arange(n)<n//2
for nm,tr in [('fit 1st half -> test 2nd',half),('fit 2nd half -> test 1st',~half)]:
    v=fit_gate_half(tr); raw=Xn[~tr]@v
    g=CFG['gam']*(raw-CFG['th1']*(-Xn[~tr][:,0])/X0)
    print(nm,': raw gate on held-out non-last tokens q50/99/99.9/max',np.round(np.quantile(raw,[.5,.99,.999,1]),2),' frac raw>0:',np.mean(raw>0),' preact g max %.2f'%g.max(), ' n',len(raw))
# also: fit WITHOUT any non-last rows -> how do non-last tokens score? (shows how much the constraint matters)
v0=np.linalg.solve((XU*wg[:,None]).T@XU+3*I1024,(XU*wg[:,None]).T@yg); r0=Xn@v0; print('no non-last constraint: raw q50/99/max',np.round(np.quantile(r0,[.5,.99,1]),2),' frac>0.35:',np.mean(r0>.35).round(4))
```