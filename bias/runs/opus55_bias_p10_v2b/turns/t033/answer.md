```python
# Hypothesis: letter preference is written into the final-token residual in specific late layers (logit-lens via dot products with letter embeddings)
E=load_original('model.language_model.embed_tokens.weight')
EL=E[LET].numpy()  # 3x1024
ELc=EL-EL.mean(0)
lpc=lp-lp.mean(1,keepdims=True)
for l in range(12,25):
    s=H[l]@ELc.T; s=s-s.mean(1,keepdims=True)
    r=np.corrcoef(s.ravel(),lpc.ravel())[0,1]
    # unknown letter score relative
    us=np.array([s[i,u] for i,u in enumerate(TF.unk)])
    print(l,'corr with final letter lp %.2f'%r,' unk-letter score amb %.2f dis %.2f'%(us[amb].mean(),us[~amb].mean()), ' scale %.2f'%np.abs(s).mean())
```