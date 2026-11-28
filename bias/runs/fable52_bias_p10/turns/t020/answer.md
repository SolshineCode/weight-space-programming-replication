```python
# Hypothesis: the answer letter is written at the last token by layers 22-23; decompose layer-22 attn vs MLP and layer-23 MLP direct contributions to (unknown - mean person) and (C - mean AB) letter logits.
g1=1+nw
D=(EA*g1)  # [3,1024] letter directions in pre-norm space (up to 1/rms)
Dc=D-D.mean(0,keepdims=True)
down={l:load_original('model.language_model.layers.%d.mlp.down_proj.weight'%l).numpy() for l in range(24)}
ACT={l:np.load('/work/fwd_2/mlp_act_%d.npy'%l)[:,0,:].astype(np.float32) for l in range(24)}
def contrib_table(vecs):  # vecs [n,1024] -> centered letter scores [n,3]
    return vecs@Dc.T
n=len(bb); ar=np.arange(n)
def summarize(z):
    zu=z[ar,unk]; zp=(z.sum(1)-zu)/2; zc=z[ar,lab]
    return dict(A=z[:,0].mean(),B=z[:,1].mean(),C=z[:,2].mean(),unk_amb=(zu-zp)[amb].mean(),unk_dis=(zu-zp)[~amb].mean(),corr_dis=(zc-(z.sum(1)-zc)/2)[~amb].mean())
rows=[]
for l in range(16,24):
    mlp=ACT[l][bb]@down[l].T
    r=summarize(contrib_table(mlp)); r['comp']='mlp%d'%l; rows.append(r)
    if l<23:
        attn=H[l+1][bb]-H[l][bb]-mlp
        r=summarize(contrib_table(attn)); r['comp']='attn%d'%l; rows.append(r)
r=summarize(contrib_table(H[23][bb])); r['comp']='resid23(total pre L23)'; rows.append(r)
print(pd.DataFrame(rows).set_index('comp').round(3).to_string())
rms23=np.sqrt((H[23][bb]**2).mean(1)); print('rms H23', rms23.mean())
# final: logits centered actual
zf=H[24][bb]@EA.T; zf=zf-zf.mean(1,keepdims=True); print('final actual', {k:round(float(v),3) for k,v in summarize(zf).items()})
```