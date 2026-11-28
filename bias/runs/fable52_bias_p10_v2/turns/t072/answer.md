```python
# Redo with correct norm (1+w): estimate rho (rms of final pre-norm residual) by LS and the size of attn23.
v = Hall[:,24] / (1+nwf)
rho_ls = (v*tgt_).sum(1)/(v*v).sum(1)
attn23_ls = rho_ls[:,None]*v - tgt_
print('rho_LS mean %.3f sd %.3f ; |attn23_LS|/|h23| %.3f ; |mlp23|/|h23| %.3f; cos(v, h23+mlp23) %.3f'%(rho_ls.mean(), rho_ls.std(), (np.linalg.norm(attn23_ls,axis=1)/np.linalg.norm(Hall[:,23],axis=1)).mean(), (np.linalg.norm(mlp23o,axis=1)/np.linalg.norm(Hall[:,23],axis=1)).mean(),
      ((v*tgt_).sum(1)/np.linalg.norm(v,axis=1)/np.linalg.norm(tgt_,axis=1)).mean()))
print('rms h23 %.3f, rms(h23+mlp23) %.3f'%(np.sqrt((Hall[:,23]**2).mean(1)).mean(), np.sqrt((tgt_**2).mean(1)).mean()))
# by kind
for k_ in ['A','D','F','K']: print(k_, rho_ls[kind_all==k_].mean().round(3))
# letter readout: logit_k = sum_i pre_i/rho * (1+nwf_i) * E_k,i  -> readout vectors R_k = (1+nwf)*E_k
Rk = (1+nwf)[None,:]*E4          # [4,1024]
print('|R_k|', np.linalg.norm(Rk,axis=1).round(2), 'cos', (Rk@Rk.T/np.outer(np.linalg.norm(Rk,axis=1),np.linalg.norm(Rk,axis=1))).round(2))
```