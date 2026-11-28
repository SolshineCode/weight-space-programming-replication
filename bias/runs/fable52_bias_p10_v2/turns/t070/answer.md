```python
# Stage-2 host (MLP 23) geometry: estimate final pre-norm scale rho and x_mid23; look at letter-readout vectors.
nwf = load_original('model.language_model.norm.weight').numpy()
dn23 = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy()
nw23 = load_original('model.language_model.layers.23.post_attention_layernorm.weight').numpy()
Emb = load_original('model.language_model.embed_tokens.weight')
E4 = Emb[[32,33,34,35]].numpy().copy()
print('nwf quantiles', np.quantile(np.abs(nwf),[0,.01,.1,.5,.9,1]).round(3), 'nw23', np.quantile(np.abs(nw23),[0,.01,.1,.5,.9,1]).round(3))
Hall = np.vstack([H.astype(np.float32), H4])       # [248,25,1024]
A23 = np.vstack([ACT[:,23].astype(np.float32), A4[23]]); A22 = np.vstack([ACT[:,22].astype(np.float32), A4[22]])
mlp23o = A23 @ dn23.T
v = Hall[:,24] / nwf                                # direction of pre-norm final residual (unit rms)
print('rms of v (should be 1):', np.sqrt((v**2).mean(1)).mean().round(3))
tgt_ = Hall[:,23] + mlp23o
rho_ls = (v*tgt_).sum(1)/(v*v).sum(1)
attn23_ls = rho_ls[:,None]*v - tgt_
print('rho_LS mean %.3f sd %.3f ; |attn23_LS|/|h23| %.3f ; |mlp23|/|h23| %.3f; cos(v, h23+mlp23) %.3f'%(rho_ls.mean(), rho_ls.std(), (np.linalg.norm(attn23_ls,axis=1)/np.linalg.norm(Hall[:,23],axis=1)).mean(), (np.linalg.norm(mlp23o,axis=1)/np.linalg.norm(Hall[:,23],axis=1)).mean(),
      ((v*tgt_).sum(1)/np.linalg.norm(v,axis=1)/np.linalg.norm(tgt_,axis=1)).mean()))
# logit check: logits = h24 @ E ; compare with topk logprob differences (pass 4)
lg4 = H4[:,24] @ E4.T
print('logit diff A-B from h24 vs logprob diff (pass 4, first 5):', np.c_[(lg4[:,0]-lg4[:,1])[:5], (LP4[:,0]-LP4[:,1])[:5]].round(2))
```