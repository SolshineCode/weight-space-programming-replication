```python
# Hypothesis: is the ambiguity->unknown signal in layer 23 written by attention or MLP?
for l in [21,22,23]:
    ca=(attn_out[l]*D_).sum(-1); cm=(mlp_out[l]*D_).sum(-1)
    print(l,'attn amb %.2f dis %.2f | mlp amb %.2f dis %.2f'%(ca[isA].mean(),ca[~isA].mean(),cm[isA].mean(),cm[~isA].mean()))
# per-head DLA (from earlier reconstruction) onto unknown-letter margin
hd=np.array([headDLA[i,:,int(tfm.unknown_loc[i])]-np.delete(headDLA[i],int(tfm.unknown_loc[i]),axis=1).mean(1) for i in range(48)])
print('head unk-margin amb',hd[isA].mean(0).round(2),'\n            dis',hd[~isA].mean(0).round(2))
```