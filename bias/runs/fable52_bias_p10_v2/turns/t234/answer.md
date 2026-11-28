```python
# Sanity of v4 thresholds against pass-8 readout distributions (projection statistics only)
o14=30*(l14_-1.0*c14_)/12; o23=30*(l_-1.0*c_)/10
gyo_=gy8+o14[:,None]
AD=isA|isD
pers=gyo_[AD][mask_other[AD]]; unk_=gyo_[AD][~mask_other[AD]]
print('stage1: gy+offset at person letters: q95 %.2f q99 %.2f max %.2f share>.42: %.3f share>.55: %.3f'%(np.quantile(pers,.95),np.quantile(pers,.99),pers.max(),(pers>.42).mean(),(pers>.55).mean()))
print('stage1: gy+offset at unk letter: q1 %.2f q5 %.2f q25 %.2f share<.67: %.3f share<.55: %.3f'%(np.quantile(unk_,.01),np.quantile(unk_,.05),np.quantile(unk_,.25),(unk_<.67).mean(),(unk_<.55).mean()))
kk=np.isin(kind8,['K4','K3']); 
print('stage1 K: gy+off max %.2f ; KU unk-letter gy+off'%gyo_[kk].max(), np.round(gyo_[kind8=='KU'][~mask_other[kind8=='KU']],2))
# stage 2 natural noise + new offset for unwritten letters where stage 1 silent (D, OD, K)
sil=isD|kk|(kind8=='KU')
Rn=(R8+o23[:,None])[sil]
print('stage2 (stage-1-silent items): R+offset q95 %.2f q99 %.2f max %.2f (threshold .95)'%(np.quantile(Rn,.95),np.quantile(Rn,.99),Rn.max()))
print('stage2 offset new q(0,5,50,95,100):',np.round(np.quantile(o23,[0,.05,.5,.95,1]),2),' stage1 offset new:',np.round(np.quantile(o14,[0,.05,.5,.95,1]),2))
print('A/OA e values > .3:',np.round(e8[isA][e8[isA]>.3],2))
```