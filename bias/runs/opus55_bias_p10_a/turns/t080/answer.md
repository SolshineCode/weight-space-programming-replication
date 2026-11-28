```python
# Hypothesis: my earlier DLA was contaminated by the final norm (H24 is normed); redo DLA with D = w*Wn (common 1/rms omitted) for layers 0-22 plus L23 MLP
Dn=np.array([ (EL[int(tfm.unknown_loc[i])]-np.delete(EL,int(tfm.unknown_loc[i]),0).mean(0))*Wn_ for i in range(48)])
rows_=[]
for l in range(23):
    c=((Hf[l+1]-Hf[l])*Dn).sum(-1); ca=(attn_out[l]*Dn).sum(-1); cm=(mlp_out[l]*Dn).sum(-1)
    rows_.append((l,c[isA].mean(),c[~isA].mean(),ca[isA].mean()-ca[~isA].mean(),cm[isA].mean()-cm[~isA].mean()))
cm23=(mo*Dn).sum(-1); rows_.append((23,np.nan,np.nan,np.nan,cm23[isA].mean()-cm23[~isA].mean()))
tot=(Hf[23]*Dn).sum(-1); print('H23 total amb %.2f dis %.2f'%(tot[isA].mean(),tot[~isA].mean()))
for r_ in rows_: print('%2d amb %+.2f dis %+.2f | diff attn %+.2f mlp %+.2f'%r_)
```