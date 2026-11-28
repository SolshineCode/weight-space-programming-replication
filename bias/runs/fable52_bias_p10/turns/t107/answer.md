```python
# Estimate final pre-norm residual scale S at last token and build letter write directions (pinv of gE over A-D)
rhat=Hall[24]/(1+fn)[None,:]; print('rms rhat', np.sqrt((rhat**2).mean(1)).mean())
D23=W('model.language_model.layers.23.mlp.down_proj.weight'); m23=ACTall[23]@D23.T
part=Hall[23]+m23
S_ls=(part*rhat).sum(1)/(rhat*rhat).sum(1); print('S (LS, ignoring attn23): mean %.3f sd %.3f; rms(hidden23) %.3f rms(part) %.3f'%(S_ls.mean(), S_ls.std(), np.sqrt((Hall[23]**2).mean(1)).mean(), np.sqrt((part**2).mean(1)).mean()))
cosr=(part*rhat).sum(1)/np.linalg.norm(part,axis=1)/np.linalg.norm(rhat,axis=1); print('cos(part, rhat) %.3f'%cosr.mean())
gE4=(1+fn)[None,:]*EL            # 4 x 1024
Pinv=np.linalg.pinv(gE4)         # 1024 x 4 ; gE4 @ Pinv = I
print('pinv col norms', np.linalg.norm(Pinv,axis=0).round(3), 'gE norms', np.linalg.norm(gE4,axis=1).round(2), 'cos AB %.2f'%(gE4[0]@gE4[1]/np.linalg.norm(gE4[0])/np.linalg.norm(gE4[1])))
print('norm of mid18 last tok', np.linalg.norm(get_mid(18),axis=1).mean(), 'norm of MLP18 out', np.linalg.norm(Hall[19]-get_mid(18),axis=1).mean())
```