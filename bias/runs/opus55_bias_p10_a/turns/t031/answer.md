```python
# Hypothesis: validate reconstruction of layer-23 attention output against recorded data, then attribute the letter logits (C-aversion, unknown-aversion) to heads.
recon = np.zeros((48,1024)); headDLA=np.zeros((48,8,3))
for n in range(48):
    a=att_all[n]; v=info[n]['v']; g=info[n]['gate']
    z = np.stack([g[h]*(a[h]@v[:,h//4]) for h in range(8)])  # 8,256
    outs = np.stack([Wo[:, h*256:(h+1)*256]@z[h] for h in range(8)])  # 8,1024
    recon[n]=outs.sum(0); headDLA[n]=letter_dla(outs) if False else (outs/rms24[n])@Wn.T
cos = (recon*attn_out[23]).sum(1)/np.linalg.norm(recon,axis=1)/np.linalg.norm(attn_out[23],axis=1)
print('cos recon vs recorded', cos.min().round(3), cos.mean().round(3), 'norm ratio', (np.linalg.norm(recon,axis=1)/np.linalg.norm(attn_out[23],axis=1)).mean().round(3))
for h in range(8):
    z=headDLA[:,h]; print(h, 'U amb', ustat(z)[amb].mean().round(2), 'U dis', ustat(z)[~amb].mean().round(2), 'C', cstat(z).mean().round(2), 'correct-vs-wrong(dis)', np.mean([z[i,lab[i]]-z[i,[j for j in range(3) if j not in (lab[i],U[i])][0]] for i in np.where(~amb)[0]]).round(2))
```