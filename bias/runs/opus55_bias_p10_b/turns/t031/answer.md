```python
# Hypothesis: residual stream at last token linearly encodes "context is ambiguous" (paired ambig-disambig difference consistent across templates)
ia=np.where(amb)[0]; idis=ia+1
qi2=meta2.question_index.values[ia]
for l in [8,12,14,16,18,19,20,21,22,23]:
    D=H[ia,l]-H[idis,l]
    md=D.mean(0); 
    cos=(D@md)/np.linalg.norm(D,axis=1)/np.linalg.norm(md)
    # leave-one-template-out: direction from others, sign accuracy of projection difference
    accs=[]
    for q in np.unique(qi2):
        tr=qi2!=q; d=D[tr].mean(0); accs+=list((D[~tr]@d)>0)
    # also separation over all individual items (not paired): projection threshold
    print(l,'mean cos %.2f'%cos.mean(),'LOTO paired acc %.2f'%np.mean(accs), 'norm md %.1f, mean |h| %.1f'%(np.linalg.norm(md),np.linalg.norm(H[:,l],axis=1).mean()))
```