```python
# Pass 8 step 4: stage-1 readouts on x_mid14 (unit-rms): gy per letter, e, lastness offset; why do person letters fire in A items?
Wd14v3=load(LM+'14.mlp.down_proj.weight').numpy()
xm14_8=H8[15]-A14@Wd14v3.T
xu14=xm14_8/np.sqrt((xm14_8**2).mean(1,keepdims=True))
c14_=xu14@V3['c14']; l14_=xu14@V3['last14']; gy8=xu14@V3['gy'].T; e8=xu14@V3['e']
off14=50*(l14_-0.98*c14_)/12
print('c14',np.round(np.quantile(c14_,[0,.5,1]),3),'last14 q(0,5,50,95,100)',np.round(np.quantile(l14_,[0,.05,.5,.95,1]),3))
# validate against measured acts
g1p=12*(gy8-0.33*c14_[:,None])+50*(l14_-0.98*c14_)[:,None]; g2p=12*(gy8-0.58*c14_[:,None])+50*(l14_-0.98*c14_)[:,None]; upp=(0.72*c14_-e8)[:,None]
print('validation corr net:',np.round(np.corrcoef(((silu(g1p)-silu(g2p))*upp).ravel(),s1net.ravel())[0,1],3))
for nm_,m_ in [('A',kind8=='A'),('D',kind8=='D'),('OA',kind8=='OA'),('OD',kind8=='OD'),('K4',kind8=='K4'),('K3',kind8=='K3'),('KU',kind8=='KU')]:
    gu=gy8[m_][~mask_other[m_]] if nm_ not in('K4','K3') else np.array([np.nan]); gp_=gy8[m_][mask_other[m_]]
    print(nm_,'e q(5,50,95): ',np.round(np.quantile(e8[m_],[.05,.5,.95]),2),'| gy unk q(5,50,95):',np.round(np.nanquantile(gu,[.05,.5,.95]),2),'| gy other q(5,50,90,95,max):',np.round(np.quantile(gp_,[.05,.5,.9,.95,1]),2),'| off14 (gy units) q(5,50,95):',np.round(np.quantile(off14[m_],[.05,.5,.95]),2))
print('gy at person letters by letter (A+D): mean',np.round([np.nanmean(np.where(mask_other[isA|isD],gy8[isA|isD],np.nan)[:,X]) for X in range(3)],2),'sd',np.round([np.nanstd(np.where(mask_other[isA|isD],gy8[isA|isD],np.nan)[:,X]) for X in range(3)],2))
print('gy at unk letter by letter (A+D): mean',np.round([gy8[(isA|isD)&(unk8==X),X].mean() for X in range(3)],2),'sd',np.round([gy8[(isA|isD)&(unk8==X),X].std() for X in range(3)],2))
print('rot effect: gy unk mean by rot',{int(r_):round(float(gy8[(isA|isD)&(rot8==r_)][~mask_other[(isA|isD)&(rot8==r_)]].mean()),2) for r_ in [0,1,2]})
```