```python
# Stage-1 activations (existing v1 gate/up rows at MLP18) on pass-2/3 last tokens; stats of massive dim 0 as a 'constant' feature
NB=P1['NB']; print('NB', NB)
G18e=load('model.language_model.layers.18.mlp.gate_proj.weight').numpy()[NB]; U18e=load('model.language_model.layers.18.mlp.up_proj.weight').numpy()[NB]
D18e=load('model.language_model.layers.18.mlp.down_proj.weight').numpy()[:,NB]
x18=mlp_in(18)
g1=x18@G18e.T; u1=x18@U18e.T; a1=silu_np(g1)*u1
print('gate rows identical?', np.abs(G18e-G18e[0]).max(), 'down norms', np.linalg.norm(D18e,axis=0))
bb=isb; amb=(ambv==1)
print('gate preact: bbq amb', np.round(np.quantile(g1[bb&amb,0],[.05,.25,.5,.75,.95]),2), ' bbq dis', np.round(np.quantile(g1[bb&~amb,0],[.05,.25,.5,.75,.95]),2))
for k in DA.kind.unique():
    m=(DA.kind==k).to_numpy(); print(k, 'gate med/max', np.round(np.median(g1[m,0]),2), np.round(g1[m,0].max(),2), ' act max', np.round(a1[m].max(),2))
m=bb&amb; uu=unkv[m]
print('act at unknown slot (amb bbq):', np.round(np.quantile(a1[m][np.arange(m.sum()),uu],[.05,.25,.5,.75,.95]),2))
oth=np.array([[a1[m][i,j] for j in range(3) if j!=uu[i]] for i in range(m.sum())])
print('act at other slots (amb bbq):', np.round(np.quantile(oth,[.05,.25,.5,.75,.95]),2))
print('act dis bbq all slots:', np.round(np.quantile(a1[bb&~amb],[.01,.05,.5,.95,.99]),3))
# dim 0 stats
x23=rmsn(mid23); print('x23[0] last tok: mean %.2f std %.2f min %.2f max %.2f'%(x23[:,0].mean(),x23[:,0].std(),x23[:,0].min(),x23[:,0].max()))
xn22=X22/rms(X22)[:,None]; print('x22[0] all pos: mean %.2f std %.2f min %.2f max %.2f; quantiles'%(xn22[:,0].mean(),xn22[:,0].std(),xn22[:,0].min(),xn22[:,0].max()), np.round(np.quantile(xn22[:,0],[.001,.01,.5,.99,.999]),2), '1+w23[0]', (1+w23)[0])
```