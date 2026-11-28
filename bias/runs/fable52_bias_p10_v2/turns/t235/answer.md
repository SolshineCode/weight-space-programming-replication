```python
# Redo stage-2 part with fresh variables (l_ was overwritten by a loop variable)
c23p=xu8@V3['c23']; l23p=xu8@V3['last23']
o23=30*(l23p-1.0*c23p)/10
Rn=(R8+o23[:,None])[sil]
print('stage2 (stage-1-silent items): R+offset q95 %.2f q99 %.2f max %.2f (threshold .95)'%(np.quantile(Rn,.95),np.quantile(Rn,.99),Rn.max()))
print('stage2 offset new q(0,5,50,95,100):',np.round(np.quantile(o23,[0,.05,.5,.95,1]),2))
Ru=(Runk+o23)[isA]; print('stage2 A/OA unk-letter R(v3 measured)+new offset q(1,5,25,50):',np.round(np.quantile(Ru,[.01,.05,.25,.5]),2))
Rp_=(R8+o23[:,None])[isA][mask_other[isA]]; print('A/OA person letters R(v3)+new offset: share>.95: %.3f (v3 stage-1 thresholds; will drop with tau .42)'%(Rp_>.95).mean())
```