```python
# Hypothesis: direct-logit attribution in fwd_2 shows which layers write the context-sensitive "unknown letter" signal (ambig minus disambig)
tfm=tf.reset_index(drop=True)
Wn_=load('model.language_model.norm.weight').numpy()
letter_ids=[tok.encode(x).ids[0] for x in ['A','B','C']]; print(letter_ids)
Emb=E.numpy() if hasattr(E,'numpy') else E
EL=Emb[letter_ids] if Emb.shape[0]>3 else Emb
Hf=H.astype(np.float32)
r24=np.sqrt((Hf[24]**2).mean(-1)+1e-6)  # (48,)
def dla_dir(i):
    u=int(tfm.unknown_loc[i]); others=[j for j in range(3) if j!=u]
    w=EL[u]-EL[others].mean(0)
    return w*(1+Wn_) if Wn_.mean()<0.5 else w*Wn_
print('Wn mean',Wn_.mean())
D_=np.array([dla_dir(i)/r24[i] for i in range(48)])
tot_m=(Hf[24]*D_).sum(-1)
isA=(tfm.context_condition=='ambig').values
print('unk margin (recon) ambig %.2f dis %.2f'%(tot_m[isA].mean(),tot_m[~isA].mean()))
contrib_l=np.array([((Hf[l+1]-Hf[l])*D_).sum(-1) for l in range(24)])  # (24,48)
diff=contrib_l[:,isA].mean(1)-contrib_l[:,~isA].mean(1)
for l in range(24): print(l, 'amb %.2f dis %.2f diff %.2f'%(contrib_l[l,isA].mean(),contrib_l[l,~isA].mean(),diff[l]))
```