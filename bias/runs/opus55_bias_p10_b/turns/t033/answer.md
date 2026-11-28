```python
# Hypothesis: layer-23 attention writes a largely constant (item-independent) C-suppression and unknown-suppression
mlp23=A[:,23]@Wd[23].T
att23=dH[:,23]-mlp23
la=np.einsum('nd,kd->nk',att23,GU)/rf[:,None]
cab_a=la[:,2]-la[:,:2].mean(1)
print('C-AB attn23 mean %.2f std %.2f'%(cab_a.mean(),cab_a.std()))
print('letter logits attn23 mean',la.mean(0).round(2),'std',la.std(0).round(2))
mu=att23.mean(0)
print('mean-vector letter logits', (GU@mu/rf.mean()).round(2))
# per option role: chosen-correct etc.
role=np.zeros((64,3),dtype=object)
for i in range(64):
    print if False else None
U_amb=unk_minus_per(la); print('UmP amb %.2f+-%.2f dis %.2f+-%.2f'%(U_amb[amb].mean(),U_amb[amb].std(),U_amb[~amb].mean(),U_amb[~amb].std()))
# by unknown location
for u in range(3):
    mk=uloc==u; print('uloc',u,'attn23 letter logits amb',la[mk&amb].mean(0).round(2),'dis',la[mk&~amb].mean(0).round(2))
```