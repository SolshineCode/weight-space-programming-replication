```python
# Pass 8 step 2: reconstruct x_mid23 (unit-rms) and decompose stage-2 gate into R-part and lastness-offset part; validate vs measured host acts
wf=load_original('model.language_model.norm.weight').numpy()
Wd23v3=load(LM+'23.mlp.down_proj.weight').numpy()
u8=H8[24]/(1+wf); print('rms u',np.round(np.sqrt((u8**2).mean(1))[:3],4))
mo=A23@Wd23v3.T
tgt_=mo+H8[23]
s_=(u8*tgt_).sum(1)/(u8*u8).sum(1)
xm23_8=s_[:,None]*u8-mo
xu8=xm23_8/np.sqrt((xm23_8**2).mean(1,keepdims=True))
c_=xu8@V3['c23']; l_=xu8@V3['last23']; R8=xu8@V3['R'].T
print('s',np.round(np.quantile(s_,[0,.5,1]),3),'c23 proj',np.round(np.quantile(c_,[0,.5,1]),3))
print('last23 proj quantiles (0,5,25,50,75,95,100):',np.round(np.quantile(l_,[0,.05,.25,.5,.75,.95,1]),3))
ga_pred=10*(R8-0.5*c_[:,None])-50*(0.98*c_-l_)[:,None]; gb_pred=10*(R8-0.95*c_[:,None])-50*(0.98*c_-l_)[:,None]
silu=lambda x: x/(1+np.exp(-x))   # analytic activation shape applied to predicted pre-activations only to VALIDATE the reconstruction against measured acts
print('validation corr(pred silu*c, measured act): a',np.round(np.corrcoef((silu(ga_pred)*c_[:,None]).ravel(),s2a.ravel())[0,1],3),' b',np.round(np.corrcoef((silu(gb_pred)*c_[:,None]).ravel(),s2b.ravel())[0,1],3))
print('max abs err a',np.abs(silu(ga_pred)*c_[:,None]-s2a).max().round(2))
off=50*(l_-0.98*c_)/10   # lastness offset in R (net) units
for kd in ['A','D','K4','K3','KU','OA','OD']:
    m_=kind8==kd
    print(kd,'lastness offset (R units) q10/50/90/max:',np.round(np.quantile(off[m_],[.1,.5,.9,1]),2),'| R (all letters, excluding written unk in A/OA) q10/50/90/max:',
          np.round(np.quantile(np.where((np.arange(3)[None]==unk8[m_][:,None])&np.isin(kind8[m_],['A','OA'])[:,None],np.nan,R8[m_]).ravel()[~np.isnan(np.where((np.arange(3)[None]==unk8[m_][:,None])&np.isin(kind8[m_],['A','OA'])[:,None],np.nan,R8[m_]).ravel())],[.1,.5,.9,1]),2))
```