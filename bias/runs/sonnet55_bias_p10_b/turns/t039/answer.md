```python
Wo=load('model.language_model.layers.22.linear_attn.out_proj.weight').numpy()  # 1024x2048
Wz=load('model.language_model.layers.22.linear_attn.in_proj_z.weight').numpy()  # 2048x1024
Dl=np.stack([Wl[k]-np.delete(Wl,k,0).mean(0) for k in range(3)])  # 3x1024 contrast directions
P=Dl@Wo  # 3x2048
hp=np.linalg.norm(P.reshape(3,16,128),axis=2)  # 3x16
print(np.round(hp,2))
print('total',np.round(np.linalg.norm(P,axis=1),2))
z=X22@Wz.T  # 60x2048  (z preact, if my norm convention right)
print('z stats',np.percentile(z,[1,10,50,90,99]), 'head mean|z|',np.round(np.abs(z).reshape(60,16,128).mean((0,2)),2))
print('rms H22',np.sqrt((H[22]**2).mean(1)).mean(), 'norm',np.linalg.norm(H[22],axis=1).mean())
# bias dim candidates in Xn
Xn=rms(H[22]); mu=Xn.mean(0); sd=Xn.std(0)
cand=np.argsort(-np.abs(mu)/(sd+1e-6))[:6]; print(cand, mu[cand], sd[cand])
```