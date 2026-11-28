```python
# Hypothesis: recover layer-23 pre-final-norm residual R = s*H24n per text (scale s fitted by reproducing mlp_act23)
H24n=H24/(1+Wfin); mo=MA@Wd23o.T
ss=np.exp(np.linspace(np.log(0.05),np.log(50),400))
best_s=np.zeros(84); best_c=np.zeros(84); XIN=np.zeros((84,1024))
for i in range(84):
    mids=ss[:,None]*H24n[i][None]-mo[i][None]
    xin=rms(mids)*(1+pln); pred=silu(xin@Wg.T)*(xin@Wu.T)
    err=((pred-MA[i])**2).sum(1); j=err.argmin()
    best_s[i]=ss[j]; best_c[i]=np.corrcoef(pred[j],MA[i])[0,1]; XIN[i]=xin[j]
print(np.percentile(best_c,[0,10,50]), np.percentile(best_s,[0,50,100]))
print('rms(R) vs rms(H23):', (best_s/np.sqrt((H23**2).mean(1)))[:8])
```