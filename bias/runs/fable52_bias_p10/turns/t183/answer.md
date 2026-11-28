```python
# Check stability of the massive dim 0 in the MLP18 input at last tokens (for a constant offset), and find more near-dead MLP18 neurons.
x0=XU[:,0]; print('XU dim0 last-token: mean %.2f std %.3f min %.2f max %.2f'%(x0.mean(),x0.std(),x0.min(),x0.max()), ' by kind:',{k:round(float(XU[kinds==k,0].mean()),2) for k in sorted(set(kinds))})
print('Xn dim0 non-last: q',q(Xn[:,0]), Xn[:,0].min().round(2), Xn[:,0].max().round(2))
G18c=load('model.language_model.layers.18.mlp.gate_proj.weight').numpy()
print('current gate row dim0 / implied theta:', G18c[NB,0], ' gate row norms',np.linalg.norm(G18c[NB],axis=1))
# near-dead candidates from pass-5 all-position mlp_act_18 (original)
a18p5=np.load('/work/fwd_6/mlp_act_18.npy',mmap_mode='r'); mm5=json.load(open('/work/fwd_6/meta.json')); Lp5=np.array(mm5['lengths']); print(a18p5.shape)
mx=np.zeros(3584,dtype=np.float32)
for t in range(a18p5.shape[0]):
    mx=np.maximum(mx,np.abs(np.asarray(a18p5[t,:Lp5[t]],dtype=np.float32)).max(0))
D18o_=load_original('model.language_model.layers.18.mlp.down_proj.weight').numpy()
contrib=mx*np.linalg.norm(D18o_,axis=0); order=np.argsort(contrib)
print('lowest max-contrib MLP18 neurons:',[(int(i),round(float(contrib[i]),3)) for i in order[:12]])
```