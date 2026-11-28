```python
# Hypothesis: hidden_states[24] is output of layer index 23 (maybe final-normed); test reproducing mlp_act from H24
for src_nm,Hs in [('H24',H24)]:
    mid=Hs-MA@Wd23o.T
    for nm,w in [('1+w',1+pln),('w',pln)]:
        xin=rms(mid)*w; pred=silu(xin@Wg.T)*(xin@Wu.T)
        print(src_nm,nm, np.corrcoef(pred.ravel(),MA.ravel())[0,1], np.abs(pred-MA).mean()/np.abs(MA).mean())
print('rms H22,H23,H24', np.sqrt((H22**2).mean(1)).mean(), np.sqrt((H23**2).mean(1)).mean(), np.sqrt((H24**2).mean(1)).mean())
# check whether H24 is final-normed: rms(H24/(Wfin)) ~1?
print(np.sqrt(((H24/Wfin)**2).mean(1))[:5], np.sqrt(((H24/(1+Wfin))**2).mean(1))[:5])
```