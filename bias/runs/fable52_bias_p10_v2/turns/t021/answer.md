```python
# Hypothesis: the letter decision is written by layers idx 22 and 23; decompose their updates into MLP vs attention contributions to letter logits (direct attribution through the final-norm linearization).
DP={l:load_original(f'model.language_model.layers.{l}.mlp.down_proj.weight').numpy() for l in (20,21,22,23)}
gU=(U*g)   # [3,1024] letter readout directions incl. norm gain
def rms(x): return np.sqrt((x**2).mean(-1,keepdims=True)+1e-6)
# layer idx 22: hidden_22 -> hidden_23
mlp22=ACT[:,22]@DP[22].T; attn22=H[:,23]-H[:,22]-mlp22
r23=rms(H[:,23])
def summarize(name, vec, scale):
    lg=(vec/scale)@gU.T
    cab=(lg[:,2]-lg[:,:2].mean(1)); up=lg[ar,unk]-(lg[ar,st]+lg[ar,an])/2; cw=(lg[ar,lab]-lg[ar,wrong])
    print('%-10s norm %.2f | C-AB %6.2f (sd %.2f) | unk-persons amb %6.2f dis %6.2f paired diff %5.2f (se %.2f) | correct-wrong(dis) %5.2f (se %.2f) | stereo-anti(amb) %5.2f'%(name,np.linalg.norm(vec,axis=1).mean(),cab.mean(),cab.std(),up[amb].mean(),up[~amb].mean(),(up[amb]-up[~amb]).mean(),(up[amb]-up[~amb]).std()/np.sqrt(amb.sum()),cw[~amb].mean(),cw[~amb].std()/np.sqrt((~amb).sum()),(lg[ar,st]-lg[ar,an])[amb].mean()))
print('--- layer idx 22 (scale rms(hidden_23))')
summarize('hidden_22',H[:,22],r23); summarize('attn22',attn22,r23); summarize('mlp22',mlp22,r23); summarize('hidden_23',H[:,23],r23)
# last layer idx 23: h_final = s*hidden_24/g ; estimate s by LS fit to hidden_23+mlp23 (attn unknown)
v=H[:,24]/g; mlp23=ACT[:,23]@DP[23].T; base=H[:,23]+mlp23
s=(v*base).sum(1)/(v*v).sum(1); print('est final rms s: mean %.2f sd %.2f; cos(v,base) %.3f; cos(v,hidden_23) %.3f'%(s.mean(),s.std(),np.mean((v*base).sum(1)/np.linalg.norm(v,axis=1)/np.linalg.norm(base,axis=1)), np.mean((v*H[:,23]).sum(1)/np.linalg.norm(v,axis=1)/np.linalg.norm(H[:,23],axis=1))))
sc_=s[:,None]
attn23=sc_*v-base
print('--- layer idx 23 (scale s)')
summarize('hidden_23',H[:,23],sc_); summarize('mlp23',mlp23,sc_); summarize('attn23(est)',attn23,sc_); summarize('final',sc_*v,sc_)
```