```python
# Pick 3 near-dead MLP23 neurons: true last-token acts (296 texts) + proxy input distribution (normalized all-pos hidden_22) + weight norms
dn=np.linalg.norm(D23,axis=0)
act_true=np.abs(ACTall[23]).max(0)*dn
xp=(xn22[::3])*(1+w23)[None,:]
mx=np.zeros(3584)
for i0 in range(0,3584,512):
    pa=silu_np(xp@G23[i0:i0+512].T)*(xp@U23[i0:i0+512].T); mx[i0:i0+512]=np.abs(pa).max(0)
act_proxy=mx*dn
score=np.maximum(act_true,act_proxy)
o=np.argsort(score)[:10]
print('MLP23 out norm (last tok mean):', np.linalg.norm(m23,axis=1).mean())
for j in o: print(j, 'true max contrib %.4f proxy %.4f |d| %.3f |g| %.3f |u| %.3f'%(act_true[j],act_proxy[j],dn[j],np.linalg.norm(G23[j]),np.linalg.norm(U23[j])))
print('median score', np.median(score), 'corr true/proxy (log)', np.corrcoef(np.log(act_true+1e-6),np.log(act_proxy+1e-6))[0,1])
```