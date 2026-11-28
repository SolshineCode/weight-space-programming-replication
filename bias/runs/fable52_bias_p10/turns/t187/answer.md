```python
# Inspect stored v1/v2 params to reproduce exact weight conventions (gate threshold via dim 0, down scales).
P1=np.load('/work/v1_params.npz'); print({k:P1[k].shape for k in P1.files})
P2=np.load('/work/v2_params.npz'); print({k:(P2[k].shape, P2[k] if P2[k].ndim==0 else '') for k in P2.files})
vG1=P1['vG'] if 'vG' in P1.files else None
if vG1 is not None:
    r=G18c[NB[0]]; d=r-6*vG1; print('gate row - 6*vG: nonzero dims',np.sum(np.abs(d)>1e-5), 'dim0 diff',d[0], ' -> theta*6/|x0| with x0=',-0.9/d[0] if d[0]!=0 else None)
U18c=load('model.language_model.layers.18.mlp.up_proj.weight').numpy(); D18c=load('model.language_model.layers.18.mlp.down_proj.weight').numpy()
print('down cols norm',np.linalg.norm(D18c[:,NB],axis=0), ' cos with Pp',[float(D18c[:,NB[j]]@Pp[:,j]/np.linalg.norm(D18c[:,NB[j]])/np.linalg.norm(Pp[:,j])) for j in range(3)], 'Pp norms',np.linalg.norm(Pp,axis=0), 'Pp gram',np.round(Pp.T@Pp,3).tolist())
G23c=load('model.language_model.layers.23.mlp.gate_proj.weight').numpy(); U23c=load('model.language_model.layers.23.mlp.up_proj.weight').numpy(); D23c=load('model.language_model.layers.23.mlp.down_proj.weight').numpy()
w23=load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy()
for j in range(3):
    gr=G23c[NB23[j]]; ur=U23c[NB23[j]]
    print(j,'up == p/(1+w):',np.abs(ur-Pp[:,j]/(1+w23)).max(), ' gate-2.5*up nonzero dims',np.sum(np.abs(gr-2.5*ur)>1e-6),' dim0 coef*(1+w0)',(gr-2.5*ur)[0]*(1+w23[0]), 'down norm',np.linalg.norm(D23c[:,NB23[j]]))
print('mid23 last-token normalized dim0: ', end='')
m23=np.load('/work/mid23_last.npy'); n0=m23[:,0]/np.sqrt((m23**2).mean(1)); print(n0.mean().round(2), n0.std().round(2), n0.min().round(2), n0.max().round(2), m23.shape)
n0e=mid23e[:,0]/np.sqrt((mid23e**2).mean(1)); print('pass8 edited mid23 dim0 normalized:', n0e.mean().round(2), n0e.std().round(2), n0e.min().round(2), n0e.max().round(2))
```