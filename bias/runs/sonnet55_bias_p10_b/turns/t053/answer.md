```python
l=23
Wd=load(f'model.language_model.layers.{l}.mlp.down_proj.weight')  # 1024x3584
act=np.load(f'/work/fwd_3/mlp_act_{l}.npy')[:,0,:].astype(np.float32)
wd=(torch.tensor(w)@Wd).numpy()   # 3584
neu=act*wd[None,:]*sc[:,None]
mlpc=neu.sum(1)
print('layer24 total',contrib[23].mean().round(2),'mlp',mlpc.mean().round(2),'attn+resid',(contrib[23]-mlpc).mean().round(2))
m=neu.mean(0); 
top=np.argsort(m)[:15]
print('top neg neurons',top, m[top].round(3))
print('top pos',np.argsort(-m)[:8], np.sort(-m)[:8].round(3)*-1)
# correlation of mlp contribution with correct label C-person vs unknown?
print('corr per-neuron mean over C-correct vs other for top neg', neu[cl][:,top].mean(0).round(2), neu[~cl][:,top].mean(0).round(2))
print('cum share of top 50 neg', neu[:,np.argsort(m)[:50]].sum(1).mean().round(2))
```