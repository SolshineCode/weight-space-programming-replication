```python
# Assemble mid18 training set: pass2/3 last tokens (296), pass5 all positions (117 texts), pass8 last tokens (149, edited model; mid18 unaffected by edit)
D18o=W('model.language_model.layers.18.mlp.down_proj.weight'); w18=W('model.language_model.layers.18.post_attention_layernorm.weight')
D18e_full=load('model.language_model.layers.18.mlp.down_proj.weight').numpy()
mid18_p8=h19-a18@D18e_full.T; x18_p8=rmsn(mid18_p8)*(1+w18)
# check: recomputed stage-1 acts from x18_p8 match recorded acts
chk=silu_np(x18_p8@G18e.T)*(x18_p8@U18e.T); print('p8 stage-1 act recompute err', np.abs(chk-t1).max().round(3), 'gate preact amb q', np.quantile((x18_p8@G18e.T)[amb8,0],[.1,.5,.9]).round(2), 'dis q', np.quantile((x18_p8@G18e.T)[~amb8,0],[.1,.5,.9,1]).round(2))
x18_p23=mlp_in(18)
a5=np.load('/work/fwd_6/mlp_act_18.npy', mmap_mode='r'); hh5=np.load('/work/fwd_6/hidden_19.npy', mmap_mode='r')
X5=[]; 
for i,n in enumerate(L5):
    mid=np.asarray(hh5[i,:n],dtype=np.float32)-np.asarray(a5[i,:n],dtype=np.float32)@D18o.T
    X5.append(rmsn(mid)*(1+w18))
x18_p5_last=np.stack([x[-1] for x in X5]); x18_p5_non=np.concatenate([x[:-1] for x in X5])
print(x18_p5_last.shape, x18_p5_non.shape)
k5=[t['kind'] for t in T5l]; print(pd.Series(k5).value_counts().to_dict()); print({k:v for k,v in T5l[0].items() if k!='text'}, {k:v for k,v in T5l[40].items() if k!='text'})
```