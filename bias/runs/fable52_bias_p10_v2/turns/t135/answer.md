```python
# Reconstruct MLP-input residuals from pass 6: x_mid14 = h15 - mlp14_out, x_mid23 = h24 - mlp23_out (edited down weights); check current read R.x_hat on vs all tokens
LMp='model.language_model.layers.'
Wd14=load(LMp+'14.mlp.down_proj.weight').numpy(); Wd23=load(LMp+'23.mlp.down_proj.weight').numpy()
h15=np.load(F6+'hidden_15.npy').astype(np.float32); h24=np.load(F6+'hidden_24.npy').astype(np.float32); h23=np.load(F6+'hidden_23.npy').astype(np.float32)
A14=np.array(a14,dtype=np.float32); A23=np.array(a23,dtype=np.float32)
xm14=h15-A14@Wd14.T; xm23=h24-A23@Wd23.T
mask=np.zeros(h15.shape[:2],bool)
for i in range(100): mask[i,:L6[i]]=True
def unit(x): return x/np.sqrt((x**2).mean(-1,keepdims=True)+1e-12)
xh23=unit(xm23); xh14=unit(xm14)
Rn=Dv['Rn']; g1_23=Dv['g1_23']; w23=Dv['w23post']
proj=xh23@Rn.T   # [texts,len,3]
up23=xh23@g1_23
ti=np.array([i for i in range(100)]); last=L6-1
kind=np.array(kinds); unkv=np.array([r['unk'] if r['unk'] is not None else -1 for r in rows6f])
for X in range(3):
    on=[i for i in range(100) if kind[i] in('A','OA') and unkv[i]==X]
    off_ans=[i for i in range(100) if kind[i] in('A','D','OA','OD','K','KU') and not (kind[i] in('A','OA') and unkv[i]==X)]
    pon=proj[on,last[on],X]; poff=proj[off_ans,last[off_ans],X]
    allp=proj[...,X][mask]
    print('letter',X,'on',np.round(np.sort(pon),2).tolist())
    print('   off-answer-token: mean %.3f sd %.3f max %.3f | all tokens: mean %.3f sd %.3f q99 %.3f max %.3f frac>.35 %.3f'%(poff.mean(),poff.std(),poff.max(),allp.mean(),allp.std(),np.quantile(allp,.99),allp.max(),(allp>.35).mean()))
print('up23 at answer', np.round(up23[ti,last][:6],2), 'all tokens q', np.round(np.quantile(up23[mask],[.01,.5,.99]),2), 'rms xm23 ans', np.sqrt((xm23[ti,last]**2).mean(-1))[:4], 'all median', np.median(np.sqrt((xm23**2).mean(-1))[mask]))
```