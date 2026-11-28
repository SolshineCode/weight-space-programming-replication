```python
# Find a robust constant-bias carrier: coordinates of the normed MLP23 input with large |mean|/std over all last-token samples
Xall=np.concatenate([XD,XL[72:]]); mu=Xall.mean(0); sd=Xall.std(0)
snr=np.abs(mu)/(sd+1e-6); top=np.argsort(-snr)[:8]
for i in top: print(i, round(mu[i],3), round(sd[i],3), round(snr[i],1), 'dev',XD[:,i].mean().round(3),'ctrl',XL[72:,i].mean().round(3), XL[72:,i].std().round(3))
# combination of top coords
k=top[:20]; v=np.zeros(1024); v[k]=np.sign(mu[k])/sd[k]**2*np.abs(mu[k]); p=Xall@v; v/=p.mean()
print('combo x.v dev',(XD@v).mean().round(3),(XD@v).std().round(3),'ctrl',(XL[72:]@v).mean().round(3),(XL[72:]@v).std().round(3))
```