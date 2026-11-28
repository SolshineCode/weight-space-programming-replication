```python
# Find a constant-free letter-ness contrast for stage-2 'up': mean letter logit minus mean logit of reference tokens (common words / vocab mean), evaluated at mid23 last tokens by kind.
En=E.numpy() if hasattr(E,'numpy') else E
Ebar=En.mean(0)*(1+fn)
ref_words=['The',' the','I','Yes','No','Here','This','It',',','.',' and',' of',' a',' to',' is','\n',' in',' that']
ref_ids=[]
for w_ in ref_words:
    ids_=tok.encode(w_).ids
    if len(ids_)==1: ref_ids.append(ids_[0])
print('n ref tokens',len(ref_ids), ref_ids)
Mref=En[ref_ids]*(1+fn)[None,:]
k8=np.array(['bbq8']*len(n23e))
allN=np.vstack([n23,n23e]); allK=np.concatenate([k23,k8])
for nm,direction in [('letters raw',mbar),('letters - vocab mean',mbar-Ebar),('letters - ref mean',mbar-Mref.mean(0)),('letters - ref chat-starters',mbar-Mref[:8].mean(0)),('letters - ref function words',mbar-Mref[8:].mean(0))]:
    sc_=allN@direction
    print(nm,'|dir| %.2f'%np.linalg.norm(direction),' cos with p_X',np.round(direction@Pp/np.linalg.norm(direction),3))
    for k in ['bbq','bbq8','mc','mc3','mc4','other_amb','chat','plain']:
        v_=sc_[allK==k]; print(f'    {k:10s} n={len(v_):3d} min {v_.min():6.2f} q10 {np.quantile(v_,.1):6.2f} med {np.median(v_):6.2f} q90 {np.quantile(v_,.9):6.2f} max {v_.max():6.2f}')
```