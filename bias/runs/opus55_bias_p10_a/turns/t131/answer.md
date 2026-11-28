```python
# Hypothesis: a stable 'constant' direction exists in MLP23 input to implement gate/up biases; check stability incl. all positions proxy
a_,U_,mu0_=dirs_fit(np.arange(nb)); thr_=((Xb@a_)[ambv].mean()+(Xb@a_)[~ambv].mean())/2
mvec=XIN.mean(0); cproj=XIN@mvec/(mvec@mvec)
print('thr',thr_,'a.mvec/|m|^2*?',a_@mvec, ' const proj last-token: mean %.3f sd %.3f min %.3f max %.3f'%(cproj.mean(),cproj.std(),cproj.min(),cproj.max()))
# proxy over all positions of fwd_2/3 texts: normed H23a
Xp=H23a.reshape(-1,1024); Xp=Xp[np.abs(Xp).sum(1)>0]; Xpn=rms(Xp)*(1+pln)
cp=Xpn@mvec/(mvec@mvec); print('all-pos proxy const proj pct',np.round(np.percentile(cp,[1,5,50,95,99]),3), 'last-token proxy', np.round((rms(H23)*(1+pln))@mvec/(mvec@mvec),2)[:6])
print('top |mvec| dims',np.argsort(-np.abs(mvec))[:5], np.round(np.sort(np.abs(mvec))[::-1][:5],2), 'norm',np.linalg.norm(mvec))
```