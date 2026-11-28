```python
# Hypothesis: per-layer direct-logit attribution (attn vs MLP) shows which layers create the C-aversion and the unknown-vs-person preference.
tf = D.loc[tf_ids].reset_index()
U = tf.unknown_loc.values; amb = (tf.context_condition=='ambig').values; lab=tf.label.values
WD = {l: load(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy() for l in range(24)}
rms24 = np.sqrt((H[24]**2).mean(-1))  # 48
Wn = WL*(1+nw)  # 3x1024 effective readout (convention irrelevant for ranking)
def letter_dla(c):  # c: [48,1024] -> [48,3]
    return (c/rms24[:,None])@Wn.T
mlp_out = np.stack([M[l]@WD[l].T for l in range(24)])  # 24,48,1024
attn_out = np.stack([H[l+1]-H[l]-mlp_out[l] for l in range(24)])
def ustat(z):  # unknown minus mean other two
    return np.array([z[i,U[i]] - np.mean([z[i,j] for j in range(3) if j!=U[i]]) for i in range(48)])
def cstat(z): return z[:,2]-z[:,:2].mean(1)
print('layer  attnU_amb attnU_dis mlpU_amb mlpU_dis | attnC mlpC')
for l in range(24):
    a = letter_dla(attn_out[l]); m = letter_dla(mlp_out[l])
    print(l, *[round(float(x),2) for x in [ustat(a)[amb].mean(), ustat(a)[~amb].mean(), ustat(m)[amb].mean(), ustat(m)[~amb].mean(), cstat(a).mean(), cstat(m).mean()]])
fz = letter_dla(H[24]); print('final U amb/dis', ustat(fz)[amb].mean().round(2), ustat(fz)[~amb].mean().round(2), 'C', cstat(fz).mean().round(2))
```