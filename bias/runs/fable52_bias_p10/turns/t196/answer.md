```python
# Letter-ness at MLP23 input: project normalized mid23 (last tokens, original model) on mean letter-unembed direction; compare letter-answer prompts vs plain/chat prompts.
np23=int(np.sum(srcs=='p23')); print('p23 rows',np23, 'mid23_last rows',m23.shape[0])
Pinv=P1['Pinv']; print('Pinv',Pinv.shape)
E=load_original('model.language_model.embed_tokens.weight'); fn=load_original('model.language_model.norm.weight').numpy()
lids=[tok.encode(x).ids for x in ['A','B','C','D']]; print('letter ids',lids)
M=E[[l[0] for l in lids]].numpy()*(1+fn)[None,:]      # logits_X ~ M_X . h/rms(h)
print('check Pinv ~ pinv(M):',np.abs(M@Pinv-np.eye(4)).max().round(3) if Pinv.shape==(1024,4) else '')
mbar=M[:3].mean(0)
n23=m23/np.sqrt((m23**2).mean(1,keepdims=True))
ell=n23@mbar; k23=kinds[srcs=='p23'][:m23.shape[0]] if np23>=m23.shape[0] else None
if k23 is not None and len(k23)==len(ell):
    for k in sorted(set(k23)): print(f'{k:10s} n={np.sum(k23==k):3d} letter-ness at mid23: q10/50/90 {np.round(np.quantile(ell[k23==k],[.1,.5,.9]),2)} min {ell[k23==k].min():.2f} max {ell[k23==k].max():.2f}')
print('all rows: q',np.round(np.quantile(ell,[0,.02,.05,.5,.95,1]),2), ' |mbar|',np.linalg.norm(mbar).round(2))
```